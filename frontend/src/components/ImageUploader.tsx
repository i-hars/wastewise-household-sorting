import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
} from "react"
import { ImagePlus, Trash2, Upload } from "lucide-react"
import type { Copy } from "../i18n"
import { maxImageBytes, maxImageMegabytes } from "../config"

interface ImageUploaderProps {
  copy: Copy
  disabled: boolean
  image: File | null
  onImageChange: (file: File | null) => void
  onValidationError: (message: string | null) => void
}

const acceptedMimeTypes = new Set(["image/jpeg", "image/png", "image/webp"])
const acceptedExtensions = /\.(jpe?g|png|webp)$/i

export function ImageUploader({
  copy,
  disabled,
  image,
  onImageChange,
  onValidationError,
}: ImageUploaderProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const [failedPreviewUrl, setFailedPreviewUrl] = useState<string | null>(null)
  const previewUrl = useMemo(() => (image ? URL.createObjectURL(image) : null), [image])
  const previewFailed = previewUrl !== null && failedPreviewUrl === previewUrl

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  function chooseFile(file: File | undefined) {
    if (!file) return
    const supported = acceptedMimeTypes.has(file.type.toLowerCase()) || acceptedExtensions.test(file.name)
    if (!supported) {
      onImageChange(null)
      onValidationError(copy.imageTypeError)
      return
    }
    if (file.size > maxImageBytes) {
      onImageChange(null)
      onValidationError(copy.imageSizeError(maxImageMegabytes))
      return
    }
    onValidationError(null)
    onImageChange(file)
  }

  function onInputChange(event: ChangeEvent<HTMLInputElement>) {
    chooseFile(event.currentTarget.files?.[0])
    event.currentTarget.value = ""
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault()
    setDragging(false)
    if (!disabled) chooseFile(event.dataTransfer.files[0])
  }

  function removeImage() {
    if (disabled) return
    onImageChange(null)
    onValidationError(null)
    setFailedPreviewUrl(null)
  }

  return (
    <div
      className={`rounded-2xl border border-dashed p-4 transition ${
        dragging ? "border-emerald-500 bg-emerald-50" : "border-slate-300 bg-slate-50/70"
      }`}
      onDragEnter={(event) => {
        event.preventDefault()
        if (!disabled) setDragging(true)
      }}
      onDragOver={(event) => event.preventDefault()}
      onDragLeave={(event) => {
        if (event.currentTarget === event.target) setDragging(false)
      }}
      onDrop={onDrop}
    >
      <div className="flex items-start gap-3">
        <div className="grid size-10 shrink-0 place-items-center rounded-xl bg-white text-emerald-700 shadow-sm">
          <ImagePlus aria-hidden="true" size={19} />
        </div>
        <div className="min-w-0 flex-1">
          <p className="text-sm font-semibold text-slate-800">{copy.optionalImage}</p>
          <p className="mt-1 text-xs leading-5 text-slate-500">{copy.imageHelp}</p>
          <p className="text-xs text-slate-500">
            {copy.imageTypes} · {copy.imageLimit(maxImageMegabytes)}
          </p>
          <div className="mt-3 flex flex-wrap items-center gap-3">
            <label
              className={`inline-flex cursor-pointer items-center gap-2 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-700 transition hover:border-emerald-400 hover:text-emerald-800 focus-within:ring-2 focus-within:ring-emerald-600 ${
                disabled ? "cursor-not-allowed opacity-60" : ""
              }`}
              htmlFor="waste-image"
            >
              <Upload aria-hidden="true" size={15} />
              {image ? copy.replaceImage : copy.chooseImage}
            </label>
            <input
              ref={inputRef}
              accept="image/jpeg,image/png,image/webp,.jpg,.jpeg,.png,.webp"
              aria-label={copy.fileInput}
              className="sr-only"
              disabled={disabled}
              id="waste-image"
              onChange={onInputChange}
              type="file"
            />
            {image && (
              <button
                className="inline-flex items-center gap-1.5 rounded-lg px-2 py-2 text-sm text-slate-600 hover:bg-white hover:text-rose-700 focus-visible:outline focus-visible:outline-2 focus-visible:outline-emerald-700 disabled:opacity-50"
                disabled={disabled}
                onClick={removeImage}
                type="button"
              >
                <Trash2 aria-hidden="true" size={15} />
                {copy.removeImage}
              </button>
            )}
          </div>
        </div>
      </div>

      {image && (
        <div className="mt-4 flex items-center gap-3 rounded-xl border border-slate-200 bg-white p-2.5">
          {previewUrl && !previewFailed ? (
            <img
              alt={copy.previewAlt}
              className="size-16 rounded-lg bg-slate-100 object-cover"
              onError={() => setFailedPreviewUrl(previewUrl)}
              src={previewUrl}
            />
          ) : (
            <div className="grid size-16 shrink-0 place-items-center rounded-lg bg-amber-50 text-amber-700">
              <ImagePlus aria-hidden="true" size={20} />
            </div>
          )}
          <div className="min-w-0">
            <p className="truncate text-sm font-medium text-slate-800">{image.name}</p>
            <p className="text-xs text-slate-500">
              {previewFailed
                ? copy.previewFailed
                : `${(image.size / 1024 / 1024).toFixed(2)} MB`}
            </p>
          </div>
        </div>
      )}
    </div>
  )
}
