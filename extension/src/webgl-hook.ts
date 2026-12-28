/**
 * MAIN-world early hook (run_at: document_start).
 *
 * Unity WebGL canvases clear their drawing buffer after compositing unless
 * `preserveDrawingBuffer: true` is enabled. Enabling it guarantees fast,
 * reliable pixel reads via `drawImage` / `getImageData` at any time without
 * ever capturing a cleared black frame.
 */
(() => {
  const proto = HTMLCanvasElement.prototype;
  const origGetContext = proto.getContext;

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  (proto as any).getContext = function (
    this: HTMLCanvasElement,
    contextId: string,
    options?: Record<string, unknown>,
  ) {
    if (
      contextId === "webgl" ||
      contextId === "webgl2" ||
      contextId === "experimental-webgl"
    ) {
      const patched = Object.assign({}, options, { preserveDrawingBuffer: true });
      return origGetContext.call(this, contextId as "webgl", patched);
    }
    return origGetContext.call(this, contextId as "2d", options);
  };
})();
