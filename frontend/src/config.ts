const configuredImageLimit = Number(import.meta.env.VITE_MAX_IMAGE_BYTES)

export const maxImageBytes =
  Number.isSafeInteger(configuredImageLimit) && configuredImageLimit >= 1024
    ? configuredImageLimit
    : 10 * 1024 * 1024

export const maxImageMegabytes = Math.max(1, Math.ceil(maxImageBytes / (1024 * 1024)))
