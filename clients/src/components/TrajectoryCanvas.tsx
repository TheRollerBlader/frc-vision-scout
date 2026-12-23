import React, { useEffect, useRef, useState, useCallback } from 'react';
import * as d3 from 'd3';

export interface TrajectoryPoint {
  timestamp: number;
  x: number;
  y: number;
  heading: number;
  velocity: number;
  scoringEvent?: boolean;
}

export interface TrajectoryCanvasProps {
  data: TrajectoryPoint[];
  width?: number;
  height?: number;
  fieldImageSrc?: string;
  onPointSelect?: (point: TrajectoryPoint) => void;
}

export const TrajectoryCanvas: React.FC<TrajectoryCanvasProps> = ({
  data,
  width = 800,
  height = 400,
  fieldImageSrc,
  onPointSelect,
}) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [selectedPoint, setSelectedPoint] = useState<TrajectoryPoint | null>(null);
  const [hoveredPoint, setHoveredPoint] = useState<TrajectoryPoint | null>(null);

  const handlePointClick = useCallback(
    (point: TrajectoryPoint) => {
      setSelectedPoint(point);
      if (onPointSelect) {
        onPointSelect(point);
      }
    },
    [onPointSelect]
  );

  useEffect(() => {
    if (!svgRef.current) return;

    const svg = d3.select(svgRef.current);
    svg.selectAll('*').remove();

    const margin = { top: 20, right: 20, bottom: 30, left: 40 };
    const innerWidth = width - margin.left - margin.right;
    const innerHeight = height - margin.top - margin.bottom;

    const g = svg
      .append('g')
      .attr('transform', `translate(${margin.left},${margin.top})`);

    const xScale = d3
      .scaleLinear()
      .domain([0, d3.max(data, (d) => d.x) || 16.5])
      .range([0, innerWidth]);

    const yScale = d3
      .scaleLinear()
      .domain([0, d3.max(data, (d) => d.y) || 8.0])
      .range([innerHeight, 0]);

    if (fieldImageSrc) {
      g.append('image')
        .attr('xlink:href', fieldImageSrc)
        .attr('width', innerWidth)
        .attr('height', innerHeight)
        .attr('opacity', 0.4);
    }

    const line = d3
      .line<TrajectoryPoint>()
      .x((d) => xScale(d.x))
      .y((d) => yScale(d.y))
      .curve(d3.curveMonotoneX);

    g.append('path')
      .datum(data)
      .attr('fill', 'none')
      .attr('stroke', '#3b82f6')
      .attr('stroke-width', 3)
      .attr('d', line);

    const points = g
      .selectAll('.dot')
      .data(data)
      .enter()
      .append('circle')
      .attr('class', 'dot')
      .attr('cx', (d) => xScale(d.x))
      .attr('cy', (d) => yScale(d.y))
      .attr('r', (d) => (d.scoringEvent ? 6 : 3))
      .attr('fill', (d) => (d.scoringEvent ? '#ef4444' : '#60a5fa'))
      .attr('stroke', '#ffffff')
      .attr('stroke-width', 1.5)
      .style('cursor', 'pointer');

    points
      .on('mouseover', (_event, d) => setHoveredPoint(d))
      .on('mouseout', () => setHoveredPoint(null))
      .on('click', (_event, d) => handlePointClick(d));

    g.append('g')
      .attr('transform', `translate(0,${innerHeight})`)
      .call(d3.axisBottom(xScale));

    g.append('g').call(d3.axisLeft(yScale));
  }, [data, width, height, fieldImageSrc, handlePointClick]);

  return (
    <div className="flex flex-col items-center p-4 bg-slate-900 rounded-xl shadow-lg border border-slate-800">
      <div className="relative">
        <svg
          ref={svgRef}
          width={width}
          height={height}
          className="overflow-visible"
        />
        {hoveredPoint && (
          <div className="absolute top-2 right-2 bg-slate-800 text-slate-200 text-xs px-2 py-1 rounded border border-slate-700 shadow">
            <p>Time: {hoveredPoint.timestamp.toFixed(2)}s</p>
            <p>Vel: {hoveredPoint.velocity.toFixed(2)} m/s</p>
            <p>Heading: {hoveredPoint.heading.toFixed(1)}°</p>
          </div>
        )}
      </div>
      {selectedPoint && (
        <div className="mt-4 w-full bg-slate-800 p-3 rounded text-slate-300 text-sm flex justify-between items-center">
          <span>
            Selected Point: X={selectedPoint.x.toFixed(2)}, Y={selectedPoint.y.toFixed(2)}
          </span>
          <button
            onClick={() => setSelectedPoint(null)}
            className="text-xs bg-slate-700 hover:bg-slate-600 px-2 py-1 rounded text-slate-200"
          >
            Clear
          </button>
        </div>
      )}
    </div>
  );
};
