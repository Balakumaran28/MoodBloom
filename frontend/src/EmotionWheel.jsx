import { memo, useEffect, useRef, useState } from "react";

// 3-layer emotion hierarchy: 6 inner -> 12 middle -> 24 outer
// Colors derived directly from the MoodBloom emotion palette
export const EMOTION_HIERARCHY = [
  {
    name: "Joy",
    // Warm Yellow #FFD166 + Coral Orange #FF7F50
    slices: ["#FFD166", "#FFBE5C", "#FFE39E"],
    textColor: "#1a1a1a",
    children: [
      { name: "Happy", children: ["Amused", "Delighted"] },
      { name: "Proud", children: ["Triumphant", "Confident"] },
    ],
  },
  {
    name: "Love",
    // Dusty Rose #F4A2B8 + Deep Burgundy #800020
    slices: ["#F4A2B8", "#F7BACB", "#FAD5DF"],
    textColor: "#2a0812",
    children: [
      { name: "Affectionate", children: ["Tender", "Caring"] },
      { name: "Peaceful", children: ["Content", "Serene"] },
    ],
  },
  {
    name: "Fear",
    // Deep Indigo #1D1E33 + Sickly Violet/Gray #5C5470
    slices: ["#2c2d4a", "#45415e", "#5C5470"],
    textColor: "#f8fafc",
    children: [
      { name: "Anxious", children: ["Nervous", "Insecure"] },
      { name: "Scared", children: ["Worried", "Overwhelmed"] },
    ],
  },
  {
    name: "Anger",
    // Crimson Red #D90429 + Charcoal Black #1A1A1A
    slices: ["#D90429", "#e33b56", "#ee6e82"],
    textColor: "#ffffff",
    children: [
      { name: "Frustrated", children: ["Annoyed", "Irritated"] },
      { name: "Hostile", children: ["Bitter", "Resentful"] },
    ],
  },
  {
    name: "Sadness",
    // Slate Blue #4A6FA5 + Muted Cool Gray #B0B8C1
    slices: ["#4A6FA5", "#6d8cb8", "#9bb0cc"],
    textColor: "#ffffff",
    children: [
      { name: "Lonely", children: ["Isolated", "Neglected"] },
      { name: "Disappointed", children: ["Melancholy", "Hopeless"] },
    ],
  },
  {
    name: "Surprise",
    // Electric Cyan #00F5D4 + Bright Magenta #FF007F
    slices: ["#00F5D4", "#5ef9e3", "#a3fcf0"],
    textColor: "#0c2420",
    children: [
      { name: "Amazed", children: ["Astonished", "Awestruck"] },
      { name: "Confused", children: ["Stunned", "Moved"] },
    ],
  },
];

function polarToCartesian(cx, cy, r, angleDeg) {
  const rad = ((angleDeg - 90) * Math.PI) / 180;
  return { x: cx + r * Math.cos(rad), y: cy + r * Math.sin(rad) };
}

function describeRingSlice(cx, cy, rIn, rOut, startDeg, endDeg) {
  const p1 = polarToCartesian(cx, cy, rOut, startDeg);
  const p2 = polarToCartesian(cx, cy, rOut, endDeg);
  const p3 = polarToCartesian(cx, cy, rIn, endDeg);
  const p4 = polarToCartesian(cx, cy, rIn, startDeg);
  const largeArc = endDeg - startDeg <= 180 ? "0" : "1";
  return [
    `M ${p1.x.toFixed(2)} ${p1.y.toFixed(2)}`,
    `A ${rOut} ${rOut} 0 ${largeArc} 1 ${p2.x.toFixed(2)} ${p2.y.toFixed(2)}`,
    `L ${p3.x.toFixed(2)} ${p3.y.toFixed(2)}`,
    `A ${rIn} ${rIn} 0 ${largeArc} 0 ${p4.x.toFixed(2)} ${p4.y.toFixed(2)}`,
    "Z",
  ].join(" ");
}

function buildSlices() {
  const inner = [];
  const middle = [];
  const outer = [];

  const innerStep = 360 / EMOTION_HIERARCHY.length;
  EMOTION_HIERARCHY.forEach((cat, i) => {
    const iStart = i * innerStep;
    const iEnd = iStart + innerStep;
    inner.push({
      label: cat.name,
      path: cat.name,
      color: cat.slices[0],
      textColor: cat.textColor,
      startDeg: iStart,
      endDeg: iEnd,
      core: cat.name,
    });

    const midStep = innerStep / cat.children.length;
    cat.children.forEach((mid, j) => {
      const mStart = iStart + j * midStep;
      const mEnd = mStart + midStep;
      middle.push({
        label: mid.name,
        path: `${cat.name} → ${mid.name}`,
        color: cat.slices[1],
        textColor: cat.textColor,
        startDeg: mStart,
        endDeg: mEnd,
        core: cat.name,
      });

      const outStep = midStep / mid.children.length;
      mid.children.forEach((outName, k) => {
        const oStart = mStart + k * outStep;
        const oEnd = oStart + outStep;
        outer.push({
          label: outName,
          path: `${cat.name} → ${mid.name} → ${outName}`,
          color: cat.slices[2],
          textColor: cat.textColor,
          startDeg: oStart,
          endDeg: oEnd,
          core: cat.name,
        });
      });
    });
  });

  return { inner, middle, outer };
}

const SLICES = buildSlices();

const EmotionWheel = memo(function EmotionWheel({
  detectedEmotion,
  detectedConfidence,
}) {
  const svgRef = useRef(null);
  const [rotations, setRotations] = useState({ inner: 0, middle: 0, outer: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const [isSpinning, setIsSpinning] = useState(false);
  const [selected, setSelected] = useState(null);
  const dragRef = useRef(null);
  const spinRafRef = useRef(null);

  const cx = 260;
  const cy = 260;

  useEffect(() => {
    return () => {
      if (spinRafRef.current) cancelAnimationFrame(spinRafRef.current);
    };
  }, []);

  // 10 full rotations (3600°): very fast spin that smoothly slows down at the end
  const spinCurve = (t) => {
    if (t < 0.65) {
      const u = t / 0.65;
      return 3060 * (0.2 * u * u + 0.8 * u);
    }
    const u = (t - 0.65) / 0.35;
    const easeOut = 1 - Math.pow(1 - u, 3);
    return 3060 + 540 * easeOut;
  };

  const triggerCenterSpin = () => {
    if (isSpinning) return;
    if (spinRafRef.current) cancelAnimationFrame(spinRafRef.current);
    setIsSpinning(true);

    const startInner = rotations.inner % 360;
    const startMiddle = rotations.middle % 360;
    const startOuter = rotations.outer % 360;
    const durationMs = 4200;
    const startTime = performance.now();

    const step = (now) => {
      const elapsed = now - startTime;
      const t = Math.min(1, elapsed / durationMs);
      const angle = spinCurve(t);
      const align = 1 - t;
      setRotations({
        inner: startInner * align + angle,
        middle: startMiddle * align + angle,
        outer: startOuter * align + angle,
      });
      if (t < 1) {
        spinRafRef.current = requestAnimationFrame(step);
      } else {
        setRotations({ inner: 0, middle: 0, outer: 0 });
        setIsSpinning(false);
        spinRafRef.current = null;
      }
    };

    spinRafRef.current = requestAnimationFrame(step);
  };

  const getPointerAngle = (clientX, clientY) => {
    const rect = svgRef.current.getBoundingClientRect();
    const scaleX = 264 / rect.width;
    const scaleY = 520 / rect.height;
    const x = 260 + (clientX - rect.left) * scaleX - cx;
    const y = (clientY - rect.top) * scaleY - cy;
    return (Math.atan2(y, x) * 180) / Math.PI;
  };

  const handlePointerDown = (ringKey, e) => {
    e.stopPropagation();
    e.currentTarget.setPointerCapture(e.pointerId);
    setIsDragging(true);
    dragRef.current = {
      ringKey,
      startAngle: getPointerAngle(e.clientX, e.clientY),
      startRot: rotations[ringKey],
      moved: false,
    };
  };

  const handlePointerMove = (e) => {
    if (!dragRef.current) return;
    const { ringKey, startAngle, startRot } = dragRef.current;
    const curr = getPointerAngle(e.clientX, e.clientY);
    let delta = curr - startAngle;
    if (delta > 180) delta -= 360;
    if (delta < -180) delta += 360;
    if (Math.abs(delta) > 2) {
      dragRef.current.moved = true;
    }
    setRotations((prev) => ({ ...prev, [ringKey]: startRot + delta }));
  };

  const handlePointerUp = () => {
    setIsDragging(false);
    dragRef.current = null;
  };

  const handleSliceKeyDown = (ringKey, item, e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      setSelected({ ring: ringKey, label: item.label, path: item.path });
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setRotations((prev) => ({ ...prev, [ringKey]: prev[ringKey] + 15 }));
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      setRotations((prev) => ({ ...prev, [ringKey]: prev[ringKey] - 15 }));
    }
  };

  const renderRing = (ringKey, items, rIn, rOut, fontSize) => {
    const rot = rotations[ringKey];
    return (
      <g
        transform={`rotate(${rot} ${cx} ${cy})`}
        onPointerDown={(e) => handlePointerDown(ringKey, e)}
        style={{
          cursor: isDragging ? "grabbing" : "grab",
          transition:
            isDragging || isSpinning
              ? "none"
              : "transform 180ms cubic-bezier(0.22, 1, 0.36, 1)",
        }}
      >
        {items.map((item) => {
          const midDeg = (item.startDeg + item.endDeg) / 2;
          const labelR = (rIn + rOut) / 2;
          const pos = polarToCartesian(cx, cy, labelR, midDeg);
          const isDetected =
            detectedEmotion &&
            item.core.toLowerCase() === detectedEmotion.toLowerCase() &&
            ringKey === "inner";
          const isSelected = selected?.label === item.label && selected?.ring === ringKey;

          let textRot = midDeg - 90;
          if (midDeg > 180) {
            textRot = midDeg + 90;
          }

          return (
            <g
              key={`${ringKey}-${item.label}`}
              className="wheel-slice-group"
              role="button"
              tabIndex={0}
              aria-pressed={isSelected}
              aria-label={`${item.path}${isDetected ? " (currently detected)" : ""}`}
              onKeyDown={(e) => handleSliceKeyDown(ringKey, item, e)}
              onClick={() => {
                if (!dragRef.current?.moved) {
                  setSelected({ ring: ringKey, label: item.label, path: item.path });
                }
              }}
            >
              <path
                className="wheel-slice-path"
                d={describeRingSlice(cx, cy, rIn, rOut, item.startDeg, item.endDeg)}
                fill={item.color}
                stroke={isDetected || isSelected ? "var(--emotion-accent)" : "var(--wheel-stroke)"}
                strokeWidth={isDetected || isSelected ? 2.6 : 1.4}
                opacity={isDetected ? 1 : 0.94}
              />
              <text
                x={pos.x}
                y={pos.y}
                textAnchor="middle"
                dominantBaseline="central"
                fontSize={fontSize}
                fontWeight={ringKey === "inner" ? "700" : "600"}
                fill={item.textColor}
                transform={`rotate(${textRot} ${pos.x} ${pos.y})`}
                style={{ pointerEvents: "none", userSelect: "none" }}
              >
                {item.label}
              </text>
            </g>
          );
        })}
      </g>
    );
  };

  return (
    <div className="wheel-bare-wrap">
      <svg
        ref={svgRef}
        viewBox="260 0 264 520"
        role="group"
        aria-label="Three-ring interactive half emotion wheel"
        className="wheel-svg"
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
      >
        {renderRing("outer", SLICES.outer, 182, 256, 9.5)}
        {renderRing("middle", SLICES.middle, 104, 182, 10.2)}
        {renderRing("inner", SLICES.inner, 40, 104, 12)}
        <g
          className="wheel-hub-group"
          role="button"
          tabIndex={0}
          aria-label="Spin all emotion wheel rings"
          onClick={triggerCenterSpin}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              triggerCenterSpin();
            }
          }}
          style={{ cursor: "pointer" }}
        >
          <circle
            cx={cx}
            cy={cy}
            r={38}
            className={detectedEmotion ? "wheel-hub-active" : ""}
            fill="var(--wheel-hub-bg)"
            stroke="var(--emotion-accent)"
            strokeWidth="2.4"
          />
          <text
            x={cx + 18}
            y={detectedConfidence != null ? cy - 6 : cy}
            textAnchor="middle"
            dominantBaseline="central"
            fontSize="9.5"
            fontWeight="700"
            fill="var(--emotion-accent)"
            style={{ pointerEvents: "none", userSelect: "none" }}
          >
            {detectedEmotion ? detectedEmotion.toUpperCase() : "SPIN"}
          </text>
          {detectedConfidence != null && (
            <text
              x={cx + 18}
              y={cy + 8}
              textAnchor="middle"
              dominantBaseline="central"
              fontSize="8.5"
              fontWeight="600"
              fill="var(--muted)"
              style={{ pointerEvents: "none", userSelect: "none" }}
            >
              {(detectedConfidence * 100).toFixed(0)}%
            </text>
          )}
        </g>
      </svg>
    </div>
  );
});

export default EmotionWheel;
