/**
 * MAIN-world early hook (run_at: document_start).
 *
 * Unity WebGL canvases clear their drawing buffer after compositing unless
 * `preserveDrawingBuffer: true` is enabled. Enabling it guarantees fast,
 * reliable pixel reads via `drawImage` / `getImageData` at any time without
 * ever capturing a cleared black frame.
 */
(() => {
  const flagKey = "__rummikubWebglHooked";
  const globalObj = globalThis as Record<string, unknown>;
  if (globalObj[flagKey]) return;
  globalObj[flagKey] = true;

  function patchPrototype(proto: { getContext?: (...args: unknown[]) => unknown } | undefined): void {
    if (!proto || typeof proto.getContext !== "function") return;
    const origGetContext = proto.getContext;
    proto.getContext = function (
      this: unknown,
      contextId: unknown,
      options?: unknown,
      ...rest: unknown[]
    ) {
      if (
        contextId === "webgl" ||
        contextId === "webgl2" ||
        contextId === "experimental-webgl"
      ) {
        const patched = Object.assign(
          {},
          typeof options === "object" && options !== null ? options : undefined,
          { preserveDrawingBuffer: true },
        );
        return origGetContext.call(this, contextId, patched, ...rest);
      }
      return origGetContext.call(this, contextId, options, ...rest);
    };
  }

  if (typeof HTMLCanvasElement !== "undefined") {
    patchPrototype(
      HTMLCanvasElement.prototype as unknown as {
        getContext?: (...args: unknown[]) => unknown;
      },
    );
  }
  if (typeof OffscreenCanvas !== "undefined") {
    patchPrototype(
      OffscreenCanvas.prototype as unknown as {
        getContext?: (...args: unknown[]) => unknown;
      },
    );
  }
})();
