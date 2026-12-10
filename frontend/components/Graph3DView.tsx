"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Html, Line, OrbitControls } from "@react-three/drei";
import type { ThreeEvent } from "@react-three/fiber";
import type { Mesh } from "three";

export interface Graph3DNode {
  id: string;
  caption?: string;
  color?: string;
  size?: number;
  selected?: boolean;
  pulsing?: boolean;
  disabled?: boolean;
  pruned?: boolean;
  tibRole?: string;
}

export interface Graph3DRelationship {
  id: string;
  from: string;
  to: string;
  caption?: string;
  color?: string;
  selected?: boolean;
  disabled?: boolean;
  pruned?: boolean;
}

export interface Graph3DViewProps {
  nodes: Graph3DNode[];
  relationships: Graph3DRelationship[];
  theme: "light" | "dark";
  onNodeClick: (node: Graph3DNode) => void;
  onNodeDoubleClick: (node: Graph3DNode) => void;
  onRelationshipClick: (relationship: Graph3DRelationship) => void;
  onCanvasClick: () => void;
}

type Position3D = [number, number, number];

export function Graph3DView({
  nodes,
  relationships,
  theme,
  onNodeClick,
  onNodeDoubleClick,
  onRelationshipClick,
  onCanvasClick,
}: Graph3DViewProps) {
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
  const [compactViewport, setCompactViewport] = useState(false);
  const radius = Math.max(3.2, Math.sqrt(nodes.length) * 0.85);
  useEffect(() => {
    const mediaQuery = window.matchMedia("(max-width: 600px)");
    const updateViewport = () => setCompactViewport(mediaQuery.matches);
    updateViewport();
    mediaQuery.addEventListener("change", updateViewport);
    return () => mediaQuery.removeEventListener("change", updateViewport);
  }, []);

  const cameraDistance = radius * (compactViewport ? 4.2 : 3.1);

  const positions = useMemo(() => {
    const result = new Map<string, Position3D>();
    const count = Math.max(nodes.length, 1);
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));

    nodes.forEach((node, index) => {
      const vertical = 1 - (2 * (index + 0.5)) / count;
      const horizontalRadius = Math.sqrt(1 - vertical * vertical);
      const angle = index * goldenAngle;
      result.set(node.id, [
        Math.cos(angle) * horizontalRadius * radius,
        vertical * radius,
        Math.sin(angle) * horizontalRadius * radius,
      ]);
    });

    return result;
  }, [nodes, radius]);
  const showAllLabels = nodes.length <= 28 && !compactViewport;
  const background = theme === "dark" ? "#0b111b" : "#eef3f8";

  return (
    <Canvas
      key={compactViewport ? "compact" : "wide"}
      role="img"
      aria-label="Interactive 3D context graph. Drag to rotate and scroll to zoom."
      style={{ width: "100%", height: "100%", display: "block" }}
      camera={{ position: [0, 0, cameraDistance], fov: 42, near: 0.1, far: 300 }}
      dpr={[1, 1.75]}
      gl={{
        alpha: false,
        antialias: true,
        preserveDrawingBuffer: true,
        powerPreference: "high-performance",
      }}
      onPointerMissed={onCanvasClick}
      fallback={
        <div className="graph-3d-fallback">
          3D rendering is unavailable in this browser. Switch to 2D.
        </div>
      }
    >
      <color attach="background" args={[background]} />
      <ambientLight intensity={theme === "dark" ? 1.25 : 1.65} />
      <pointLight
        position={[radius, radius, radius]}
        intensity={theme === "dark" ? 36 : 24}
      />
      <pointLight
        position={[-radius, -radius * 0.5, -radius]}
        intensity={theme === "dark" ? 16 : 12}
        color="#70b8ff"
      />

      {relationships.map((relationship) => {
        const from = positions.get(relationship.from);
        const to = positions.get(relationship.to);
        if (!from || !to) return null;
        const color =
          theme === "light" && relationship.color === "#A0AEC0"
            ? "#64748b"
            : relationship.color || "#8492a8";

        return (
          <Line
            key={relationship.id}
            points={[from, to]}
            color={relationship.pruned ? "#475569" : color}
            lineWidth={relationship.pruned ? 0.9 : relationship.selected ? 2.5 : 1.75}
            transparent
            opacity={
              relationship.pruned
                ? 0.14
                : relationship.selected
                  ? 1
                  : theme === "dark"
                    ? 0.68
                    : 0.82
            }
            onClick={(event: ThreeEvent<MouseEvent>) => {
              event.stopPropagation();
              onRelationshipClick(relationship);
            }}
          />
        );
      })}

      {nodes.map((node) => {
        const position = positions.get(node.id);
        if (!position) return null;

        return (
          <GraphNodeMesh
            key={node.id}
            node={node}
            position={position}
            showLabel={showAllLabels || node.selected || hoveredNodeId === node.id}
            isHovered={hoveredNodeId === node.id}
            onClick={() => onNodeClick(node)}
            onDoubleClick={() => onNodeDoubleClick(node)}
            onHover={() => setHoveredNodeId(node.id)}
            onBlur={() => setHoveredNodeId(null)}
          />
        );
      })}

      <OrbitControls
        makeDefault
        enableDamping
        dampingFactor={0.08}
        rotateSpeed={0.65}
        zoomSpeed={0.8}
        minDistance={radius * 0.85}
        maxDistance={radius * 5}
      />
    </Canvas>
  );
}

function GraphNodeMesh({
  node,
  position,
  showLabel,
  isHovered,
  onClick,
  onDoubleClick,
  onHover,
  onBlur,
}: {
  node: Graph3DNode;
  position: Position3D;
  showLabel: boolean;
  isHovered: boolean;
  onClick: () => void;
  onDoubleClick: () => void;
  onHover: () => void;
  onBlur: () => void;
}) {
  const color = node.color || "#718096";
  const scale = Math.min(0.38, Math.max(0.23, (node.size || 20) / 80));
  const haloRef = useRef<Mesh>(null);

  useFrame(({ clock }) => {
    if (!haloRef.current) return;
    if (node.pulsing) {
      const pulse = 1 + 0.24 * Math.sin(clock.getElapsedTime() * 3.8);
      const s = (node.selected ? scale * 1.75 : scale * 1.45) * pulse;
      haloRef.current.scale.set(s, s, s);
    }
  });

  return (
    <group
      position={position}
      onClick={(event: ThreeEvent<MouseEvent>) => {
        event.stopPropagation();
        onClick();
      }}
      onDoubleClick={(event: ThreeEvent<MouseEvent>) => {
        event.stopPropagation();
        onDoubleClick();
      }}
      onPointerOver={(event: ThreeEvent<PointerEvent>) => {
        event.stopPropagation();
        onHover();
      }}
      onPointerOut={onBlur}
    >
      <mesh ref={haloRef} scale={node.selected ? scale * 1.65 : scale * 1.35}>
        <sphereGeometry args={[1, 24, 24]} />
        <meshBasicMaterial
          color={color}
          transparent
          opacity={
            node.pruned
              ? 0.03
              : node.pulsing
                ? 0.36
                : node.selected
                  ? 0.28
                  : 0.12
          }
          depthWrite={false}
        />
      </mesh>
      <mesh scale={scale}>
        <sphereGeometry args={[1, 32, 32]} />
        <meshStandardMaterial
          color={color}
          emissive={color}
          emissiveIntensity={node.pruned ? 0.03 : node.selected ? 0.65 : 0.2}
          transparent={Boolean(node.pruned)}
          opacity={node.pruned ? 0.22 : 1}
          roughness={0.28}
          metalness={0.12}
        />
      </mesh>
      {showLabel && node.caption && !node.pruned && (
        <Html center distanceFactor={10} position={[0, scale + 0.12, 0]} zIndexRange={[10, 0]}>
          <span className="graph-3d-label">{node.caption}</span>
        </Html>
      )}
      {node.pruned && showLabel && isHovered && node.caption && (
        <Html center distanceFactor={10} position={[0, scale + 0.12, 0]} zIndexRange={[10, 0]}>
          <span className="graph-3d-label" style={{ opacity: 0.6 }}>
            {node.caption} (pruned)
          </span>
        </Html>
      )}
    </group>
  );
}
