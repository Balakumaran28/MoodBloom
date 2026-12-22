import { memo } from "react";

/**
 * Procedural holographic SVG plant inspired by neon-green/cyan translucent botanical rendering.
 * Renders deterministically from stageIndex (1..6), level (1..10), waterLevel (0..100),
 * and emotional-growth dimensions (awareness, resilience, etc.).
 */
function Leaf({ x, y, angle, scale = 1, veinOpacity = 0.85, droop = 0 }) {
  const finalAngle = angle + droop;
  return (
    <g
      transform={`translate(${x}, ${y}) rotate(${finalAngle}) scale(${scale})`}
      className="holo-leaf"
    >
      {/* Outer translucent glowing leaf blade */}
      <path
        d="M 0 0 C -18 -16, -22 -46, 0 -68 C 22 -46, 18 -16, 0 0 Z"
        fill="url(#holoLeafFill)"
        stroke="url(#holoLeafEdge)"
        strokeWidth="1.4"
      />
      {/* Central midrib vein */}
      <path
        d="M 0 -2 Q 0 -35 0 -64"
        stroke="#86fff3"
        strokeWidth="1.15"
        strokeOpacity={veinOpacity}
        fill="none"
      />
      {/* Lateral internal veins */}
      <g stroke="#64ffba" strokeWidth="0.75" strokeOpacity={veinOpacity * 0.78} fill="none">
        <path d="M 0 -16 Q -8 -23 -12 -30" />
        <path d="M 0 -16 Q 8 -23 12 -30" />
        <path d="M 0 -31 Q -10 -38 -13 -45" />
        <path d="M 0 -31 Q 10 -38 13 -45" />
        <path d="M 0 -46 Q -6 -51 -8 -56" />
        <path d="M 0 -46 Q 6 -51 8 -56" />
      </g>
    </g>
  );
}

const DigitalPlant = memo(function DigitalPlant({
  stageIndex = 1,
  level = 1,
  waterLevel = 75,
  awarenessScore = null,
  resilienceScore = null,
  isWatering = false,
}) {
  const droop = waterLevel < 25 ? 10 : waterLevel < 40 ? 4 : 0;
  const glowOpacity = waterLevel < 25 ? 0.68 : 1.0;
  const veinOpacity =
    awarenessScore != null ? Math.min(1, 0.55 + (awarenessScore / 100) * 0.45) : 0.75;
  const rootStrength =
    resilienceScore != null ? 1.0 + (resilienceScore / 100) * 0.9 : 1.0;

  return (
    <svg
      viewBox="0 0 420 420"
      className="digital-plant-svg"
      role="img"
      aria-label={`Digital holographic plant at stage ${stageIndex}, level ${level}`}
      style={{ opacity: glowOpacity }}
    >
      <defs>
        <radialGradient id="soilGlow" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor={isWatering ? "#38efff" : "#35f29a"} stopOpacity="0.48" />
          <stop offset="55%" stopColor="#0f4c5c" stopOpacity="0.22" />
          <stop offset="100%" stopColor="#040b16" stopOpacity="0" />
        </radialGradient>

        <linearGradient id="holoStemGrad" x1="0" y1="1" x2="0" y2="0">
          <stop offset="0%" stopColor="#16a37f" />
          <stop offset="55%" stopColor="#3ef79e" />
          <stop offset="100%" stopColor="#7efce8" />
        </linearGradient>

        <linearGradient id="holoLeafFill" x1="0" y1="1" x2="0" y2="0">
          <stop offset="0%" stopColor="#0ea57a" stopOpacity="0.24" />
          <stop offset="55%" stopColor="#38f896" stopOpacity="0.34" />
          <stop offset="100%" stopColor="#7cfcf0" stopOpacity="0.45" />
        </linearGradient>

        <linearGradient id="holoLeafEdge" x1="0" y1="1" x2="0" y2="0">
          <stop offset="0%" stopColor="#2dd4bf" />
          <stop offset="100%" stopColor="#8effb8" />
        </linearGradient>

        <filter id="holoGlow" x="-30%" y="-30%" width="160%" height="160%">
          <feGaussianBlur stdDeviation="3.2" result="blur" />
          <feMerge>
            <feMergeNode in="blur" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>
      </defs>

      {/* Illuminated ground / soil horizon */}
      <ellipse cx="210" cy="350" rx="145" ry="30" fill="url(#soilGlow)" />
      <ellipse
        cx="210"
        cy="348"
        rx="115"
        ry="12"
        fill="none"
        stroke={isWatering ? "#38efff" : "#3ef79e"}
        strokeOpacity="0.35"
        strokeWidth="1.2"
      />

      {/* Root system (grows with stage & resilience) */}
      <g
        filter="url(#holoGlow)"
        stroke={isWatering ? "#4af2ff" : "#2be39b"}
        strokeLinecap="round"
        fill="none"
        opacity={stageIndex >= 2 ? 0.72 : 0.45}
      >
        <path d="M 210 346 Q 196 364 176 374" strokeWidth={1.3 * rootStrength} />
        <path d="M 210 346 Q 224 365 244 374" strokeWidth={1.3 * rootStrength} />
        {stageIndex >= 3 && (
          <>
            <path d="M 204 352 Q 178 360 154 364" strokeWidth={1.0 * rootStrength} />
            <path d="M 216 352 Q 242 360 266 364" strokeWidth={1.0 * rootStrength} />
          </>
        )}
        {stageIndex >= 4 && (
          <>
            <path d="M 192 362 Q 172 378 158 386" strokeWidth={0.9 * rootStrength} />
            <path d="M 228 362 Q 248 378 262 386" strokeWidth={0.9 * rootStrength} />
            <path d="M 210 350 Q 210 374 206 390" strokeWidth={1.1 * rootStrength} />
          </>
        )}
      </g>

      {/* Stage 1: Seed */}
      {stageIndex === 1 && (
        <g filter="url(#holoGlow)" className="holo-sway">
          <ellipse
            cx="210"
            cy="336"
            rx="15"
            ry="20"
            fill="url(#holoLeafFill)"
            stroke="#7efce8"
            strokeWidth="1.8"
          />
          <path d="M 210 320 Q 214 336 210 352" stroke="#8effb8" strokeWidth="1.2" fill="none" />
        </g>
      )}

      {/* Stage 2+: Stem, Branches & Leaves */}
      {stageIndex >= 2 && (
        <g filter="url(#holoGlow)" className="holo-sway">
          {/* Central stem scaling smoothly with stage */}
          {stageIndex === 2 && (
            <>
              <path d="M 210 348 Q 207 315 210 278" stroke="url(#holoStemGrad)" strokeWidth="3.2" fill="none" strokeLinecap="round" />
              <Leaf x={209} y={292} angle={-38} scale={0.62} veinOpacity={veinOpacity} droop={droop} />
              <Leaf x={210} y={285} angle={38} scale={0.62} veinOpacity={veinOpacity} droop={droop} />
            </>
          )}

          {stageIndex === 3 && (
            <>
              <path d="M 210 348 Q 204 290 210 215" stroke="url(#holoStemGrad)" strokeWidth="3.8" fill="none" strokeLinecap="round" />
              <Leaf x={208} y={295} angle={-48} scale={0.78} veinOpacity={veinOpacity} droop={droop} />
              <Leaf x={209} y={280} angle={46} scale={0.78} veinOpacity={veinOpacity} droop={droop} />
              <Leaf x={208} y={248} angle={-34} scale={0.72} veinOpacity={veinOpacity} droop={droop} />
              <Leaf x={210} y={236} angle={34} scale={0.72} veinOpacity={veinOpacity} droop={droop} />
              <Leaf x={210} y={216} angle={0} scale={0.65} veinOpacity={veinOpacity} droop={0} />
            </>
          )}

          {stageIndex >= 4 && (
            <>
              {/* Main trunk */}
              <path
                d={stageIndex >= 5 ? "M 210 348 Q 203 260 210 135" : "M 210 348 Q 204 270 210 170"}
                stroke="url(#holoStemGrad)"
                strokeWidth={stageIndex >= 5 ? 5 : 4.2}
                fill="none"
                strokeLinecap="round"
              />
              {/* Lower left & right branches */}
              <path d="M 207 285 Q 175 262 152 232" stroke="url(#holoStemGrad)" strokeWidth="2.8" fill="none" strokeLinecap="round" />
              <path d="M 208 268 Q 242 246 266 218" stroke="url(#holoStemGrad)" strokeWidth="2.8" fill="none" strokeLinecap="round" />

              {/* Lower branch leaves */}
              <Leaf x={174} y={258} angle={-62} scale={0.86} veinOpacity={veinOpacity} droop={droop} />
              <Leaf x={152} y={232} angle={-38} scale={0.92} veinOpacity={veinOpacity} droop={droop} />
              <Leaf x={242} y={244} angle={60} scale={0.86} veinOpacity={veinOpacity} droop={droop} />
              <Leaf x={266} y={218} angle={38} scale={0.92} veinOpacity={veinOpacity} droop={droop} />

              {/* Mid-stem leaves */}
              <Leaf x={207} y={222} angle={-42} scale={0.88} veinOpacity={veinOpacity} droop={droop} />
              <Leaf x={209} y={208} angle={44} scale={0.88} veinOpacity={veinOpacity} droop={droop} />
              <Leaf x={210} y={172} angle={-18} scale={0.78} veinOpacity={veinOpacity} droop={droop} />
            </>
          )}

          {stageIndex >= 5 && (
            <>
              {/* Upper branches */}
              <path d="M 208 195 Q 178 168 158 136" stroke="url(#holoStemGrad)" strokeWidth="2.4" fill="none" strokeLinecap="round" />
              <path d="M 210 182 Q 240 156 262 126" stroke="url(#holoStemGrad)" strokeWidth="2.4" fill="none" strokeLinecap="round" />

              <Leaf x={176} y={164} angle={-54} scale={0.84} veinOpacity={veinOpacity} droop={droop} />
              <Leaf x={158} y={136} angle={-28} scale={0.88} veinOpacity={veinOpacity} droop={droop} />
              <Leaf x={242} y={154} angle={54} scale={0.84} veinOpacity={veinOpacity} droop={droop} />
              <Leaf x={262} y={126} angle={28} scale={0.88} veinOpacity={veinOpacity} droop={droop} />
              <Leaf x={210} y={136} angle={0} scale={0.82} veinOpacity={veinOpacity} droop={0} />
            </>
          )}

          {stageIndex >= 6 && (
            <>
              {/* Flourishing crown cluster & luminous blossom */}
              <Leaf x={196} y={142} angle={-32} scale={0.76} veinOpacity={veinOpacity} droop={droop} />
              <Leaf x={224} y={142} angle={32} scale={0.76} veinOpacity={veinOpacity} droop={droop} />
              <Leaf x={138} y={248} angle={-72} scale={0.72} veinOpacity={veinOpacity} droop={droop} />
              <Leaf x={282} y={232} angle={72} scale={0.72} veinOpacity={veinOpacity} droop={droop} />
              <circle cx="210" cy="84" r="6.5" fill="#8effb8" fillOpacity="0.85" />
              <circle cx="210" cy="84" r="13" fill="none" stroke="#38efff" strokeOpacity="0.55" strokeWidth="1.2" />
            </>
          )}
        </g>
      )}
    </svg>
  );
});

export default DigitalPlant;
