import Module, { registerHooks } from 'node:module';

// Workaround: this host's Application Control policy blocks rollup's native
// .node binary (hash-based block on @rollup/rollup-win32-x64-msvc). Redirect
// both the bare specifier and the binary's require to @rollup/wasm-node,
// which exposes the identical API via WebAssembly (allowed by the policy).
// The native rollup package itself is kept on disk and untouched.

// ESM path: bare `rollup` imports (Vite's chunks) resolve to the WASM build.
registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === 'rollup') {
      return nextResolve('@rollup/wasm-node', context);
    }

    return nextResolve(specifier, context);
  },
});

// CJS path: registerHooks does not intercept require(). When the real
// rollup's dist/native.js is reached (ESM->CJS translator), it requires
// the blocked binary; redirect that single require to the WASM bindings.
const originalLoad = Module._load;
Module._load = function patchedLoad(request, parent, isMain) {
  return request === '@rollup/rollup-win32-x64-msvc'
    ? originalLoad.call(this, '@rollup/wasm-node/dist/native.js', parent, isMain)
    : originalLoad.call(this, request, parent, isMain);
};
