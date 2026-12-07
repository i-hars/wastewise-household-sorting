export const canonicalRoutes = [
  "residual_waste",
  "organic_waste",
  "paper_cardboard",
  "packaging_recyclables",
  "glass",
  "textiles",
  "electrical_waste",
  "hazardous_waste",
  "bulky_waste",
  "deposit_return",
  "reuse_donation",
  "unknown",
] as const

export type CanonicalRoute = (typeof canonicalRoutes)[number]
export type City = "duesseldorf" | "bonn"
export type Language = "en" | "de" | "tr"

export interface Evidence {
  doc_id: string
  city: City
  title: string
  source_name: string
  source_url: string
  excerpt: string
  route: CanonicalRoute
  verified: boolean
}

export interface AnswerResponse {
  item: string
  route: CanonicalRoute
  explanation: string
  source_url: string | null
  evidence: Evidence[]
  clarification_needed: boolean
  clarification_question: string | null
  language: Language
  usage: {
    model: string
    prompt_tokens: number
    completion_tokens: number
  } | null
}

export interface ServiceHealth {
  status: "ok"
  service: "wastewise"
  knowledge_records: number
  retrieval_mode: string
  gemini_enabled: boolean
}
