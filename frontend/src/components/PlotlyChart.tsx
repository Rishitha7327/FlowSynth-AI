import React, { useEffect, useRef } from 'react';
import Plotly from 'plotly.js-dist-min';
import { DESIGN_TOKENS } from '../styles/tokens';

interface PlotlyChartProps {
  data: Plotly.Data[];
  layout?: Partial<Plotly.Layout>;
  height?: number;
}

export const PlotlyChart: React.FC<PlotlyChartProps> = ({
  data,
  layout = {},
  height = 340,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const mergedLayout: Partial<Plotly.Layout> = {
      height,
      margin: { t: 28, r: 20, b: 48, l: 56 },
      paper_bgcolor: DESIGN_TOKENS.colors.white,
      plot_bgcolor: DESIGN_TOKENS.colors.white,
      font: {
        family: 'Inter, -apple-system, BlinkMacSystemFont, sans-serif',
        color: DESIGN_TOKENS.colors.charcoal,
        size: 12,
      },
      xaxis: {
        gridcolor: '#EDF2F7',
        linecolor: DESIGN_TOKENS.colors.border,
        ...(layout.xaxis ?? {}),
      },
      yaxis: {
        gridcolor: '#EDF2F7',
        linecolor: DESIGN_TOKENS.colors.border,
        ...(layout.yaxis ?? {}),
      },
      legend: {
        orientation: 'h',
        y: 1.12,
        x: 0,
        ...(layout.legend ?? {}),
      },
      ...layout,
    };

    Plotly.newPlot(el, data, mergedLayout, {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ['lasso2d', 'select2d'],
    });

    const handleResize = () => {
      if (containerRef.current) {
        Plotly.Plots.resize(containerRef.current);
      }
    };
    window.addEventListener('resize', handleResize);
    return () => {
      window.removeEventListener('resize', handleResize);
      Plotly.purge(el);
    };
  }, [data, layout, height]);

  return <div ref={containerRef} style={{ width: '100%' }} />;
};
