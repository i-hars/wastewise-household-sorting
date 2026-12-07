import "@testing-library/jest-dom/vitest"

Object.defineProperty(URL, "createObjectURL", {
  configurable: true,
  value: () => "blob:http://localhost/waste-preview",
})
Object.defineProperty(URL, "revokeObjectURL", {
  configurable: true,
  value: () => undefined,
})
