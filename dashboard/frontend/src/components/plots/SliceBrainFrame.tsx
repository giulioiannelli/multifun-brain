// Full-width iframe for the backend's nilearn slice viewer (`view_img` pages:
// sagittal | coronal | axial in one horizontal strip). The page reports its own
// content height via postMessage (see `glassbrain._fit_slices_to_frame`), so the
// frame takes the strip's height instead of a fixed box with empty space below.
import { useEffect, useRef, useState } from "react";

export function SliceBrainFrame({ src, title }: { src: string; title: string }) {
  const ref = useRef<HTMLIFrameElement>(null);
  const [height, setHeight] = useState<number | null>(null);

  useEffect(() => {
    setHeight(null);
    const onMsg = (e: MessageEvent) => {
      if (e.source !== ref.current?.contentWindow) return;
      const d = e.data as { kind?: string; height?: number };
      if (d?.kind === "mfb-frame-height" && typeof d.height === "number" && d.height > 0) {
        setHeight(Math.ceil(d.height));
      }
    };
    window.addEventListener("message", onMsg);
    return () => window.removeEventListener("message", onMsg);
  }, [src]);

  return (
    <iframe
      key={src}
      ref={ref}
      className={"slice-brain-frame" + (height ? "" : " loading")}
      style={height ? { height } : undefined}
      src={src}
      title={title}
      loading="lazy"
    />
  );
}
