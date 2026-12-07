import { canonicalRoutes, type AnswerResponse, type City, type Language, type ServiceHealth } from "./types"

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "/api").replace(/\/+$/, "")
const officialSourceHosts: Record<City, readonly string[]> = {
  duesseldorf: ["awista-kommunal.de", "duesseldorf.de"],
  bonn: ["bonnorange.de", "bonn.de"],
}

export class ApiError extends Error {
  readonly status?: number

  constructor(message: string, status?: number) {
    super(message)
    this.name = "ApiError"
    this.status = status
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
}

function isOfficialUrl(value: unknown, city: City): value is string {
  if (typeof value !== "string") return false
  try {
    const url = new URL(value)
    const hostname = url.hostname.toLowerCase()
    return (
      url.protocol === "https:" &&
      officialSourceHosts[city].some(
        (domain) => hostname === domain || hostname.endsWith(`.${domain}`),
      )
    )
  } catch {
    return false
  }
}

function detailMessage(payload: unknown): string | undefined {
  if (!isRecord(payload)) return undefined
  const detail = payload.detail
  if (typeof detail === "string" && detail.trim()) return detail
  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) => (isRecord(item) && typeof item.msg === "string" ? item.msg : ""))
      .filter(Boolean)
    if (messages.length) return messages.join("; ")
  }
  return undefined
}

async function responsePayload(response: Response): Promise<unknown> {
  try {
    return await response.json()
  } catch {
    return undefined
  }
}

export async function getServiceHealth(signal?: AbortSignal): Promise<ServiceHealth> {
  let response: Response
  try {
    response = await fetch(`${API_BASE_URL}/health`, { signal })
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error
    throw new ApiError("The WasteWise service is not reachable.")
  }
  const payload = await responsePayload(response)
  if (!response.ok) {
    throw new ApiError(detailMessage(payload) ?? `The service returned HTTP ${response.status}.`, response.status)
  }
  if (
    !isRecord(payload) ||
    payload.status !== "ok" ||
    payload.service !== "wastewise" ||
    typeof payload.knowledge_records !== "number" ||
    typeof payload.retrieval_mode !== "string" ||
    typeof payload.gemini_enabled !== "boolean"
  ) {
    throw new ApiError("The service returned an invalid health response.")
  }
  return {
    status: "ok",
    service: "wastewise",
    knowledge_records: payload.knowledge_records,
    retrieval_mode: payload.retrieval_mode,
    gemini_enabled: payload.gemini_enabled,
  }
}

function isAnswerResponse(
  payload: unknown,
  city: City,
  language: Language,
): payload is AnswerResponse {
  if (!isRecord(payload)) return false
  if (
    typeof payload.item !== "string" ||
    !payload.item.trim() ||
    typeof payload.route !== "string" ||
    !canonicalRoutes.includes(payload.route as (typeof canonicalRoutes)[number]) ||
    typeof payload.explanation !== "string" ||
    !payload.explanation.trim() ||
    payload.language !== language ||
    typeof payload.clarification_needed !== "boolean" ||
    !Array.isArray(payload.evidence) ||
    !(payload.source_url === null || isOfficialUrl(payload.source_url, city))
  ) {
    return false
  }

  const evidenceIsValid = payload.evidence.every((item) => {
    if (!isRecord(item)) return false
    return (
      typeof item.doc_id === "string" &&
      item.city === city &&
      typeof item.title === "string" &&
      typeof item.source_name === "string" &&
      isOfficialUrl(item.source_url, city) &&
      typeof item.excerpt === "string" &&
      typeof item.route === "string" &&
      canonicalRoutes.includes(item.route as (typeof canonicalRoutes)[number]) &&
      item.verified === true
    )
  })
  if (!evidenceIsValid) return false

  if (
    payload.clarification_needed &&
    (payload.route !== "unknown" ||
      typeof payload.clarification_question !== "string" ||
      !payload.clarification_question.trim())
  ) {
    return false
  }
  if (!payload.clarification_needed && payload.clarification_question !== null) return false
  if (
    payload.source_url !== null &&
    !payload.evidence.some((item) => isRecord(item) && item.source_url === payload.source_url)
  ) {
    return false
  }
  if (
    payload.route !== "unknown" &&
    (!payload.source_url ||
      payload.evidence.length === 0 ||
      !payload.evidence.some((item) => isRecord(item) && item.route === payload.route))
  ) {
    return false
  }
  return true
}

export async function submitAnswer(
  input: { question: string; city: City; language: Language; image: File | null },
): Promise<AnswerResponse> {
  const body = new FormData()
  body.set("question", input.question.trim())
  body.set("city", input.city)
  body.set("language", input.language)
  if (input.image) body.set("image", input.image)

  const controller = new AbortController()
  const timeout = window.setTimeout(() => controller.abort("request-timeout"), 180_000)
  try {
    let response: Response
    try {
      response = await fetch(`${API_BASE_URL}/answer`, {
        method: "POST",
        body,
        signal: controller.signal,
      })
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") {
        throw new ApiError("The request timed out. The image model may still be loading.")
      }
      throw new ApiError("The WasteWise service is not reachable. Check that the backend is running.")
    }

    const payload = await responsePayload(response)
    if (!response.ok) {
      throw new ApiError(
        detailMessage(payload) ?? `The service returned HTTP ${response.status}.`,
        response.status,
      )
    }
    if (!isAnswerResponse(payload, input.city, input.language)) {
      throw new ApiError(
        "The service returned an invalid or city-mismatched answer. No result was displayed.",
      )
    }
    return payload
  } finally {
    window.clearTimeout(timeout)
  }
}
