import { cleanup, render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import App from "./App"
import type { AnswerResponse, City, Language, ServiceHealth } from "./types"

const health: ServiceHealth = {
  status: "ok",
  service: "wastewise",
  knowledge_records: 22,
  retrieval_mode: "local_lexical",
  gemini_enabled: false,
}

function answer(city: City, language: Language): AnswerResponse {
  const isBonn = city === "bonn"
  const url = isBonn
    ? "https://www.bonnorange.de/service/privatpersonen/abfaelle-tonnen-co/uebersicht"
    : "https://www.awista-kommunal.de/abfall-abc/obstrest"
  return {
    item: isBonn ? "banana peel" : "banana peel",
    route: "organic_waste",
    explanation: "The city's official guidance supports this route.",
    source_url: url,
    evidence: [
      {
        doc_id: isBonn ? "bonn-organic-food-scraps" : "dus-fruit-scraps",
        city,
        title: isBonn ? "Biotonne" : "Obstreste",
        source_name: isBonn ? "bonnorange" : "AWISTA Kommunal Düsseldorf",
        source_url: url,
        excerpt: isBonn
          ? "Fruit and vegetable scraps belong in the Bonn biowaste collection."
          : "Fruit scraps belong in Düsseldorf's biowaste collection.",
        route: "organic_waste",
        verified: true,
      },
    ],
    clarification_needed: false,
    clarification_question: null,
    language,
    usage: null,
  }
}

function jsonResponse(payload: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => payload,
  } as Response
}

function createFetch(answerResponse: unknown = answer("duesseldorf", "en")) {
  const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (input) => {
    if (String(input).endsWith("/health")) return jsonResponse(health)
    return jsonResponse(answerResponse)
  })
  vi.stubGlobal("fetch", fetchMock)
  return fetchMock
}

describe("WasteWise application", () => {
  beforeEach(() => {
    createFetch()
  })

  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
  })

  it("submits selected city and language to the real answer contract and renders its source", async () => {
    const user = userEvent.setup()
    const fetchMock = createFetch(answer("bonn", "tr"))
    render(<App />)

    await user.selectOptions(screen.getByLabelText("City"), "bonn")
    await user.selectOptions(screen.getByLabelText("Answer language"), "tr")
    await user.type(screen.getByRole("textbox"), "Muz kabuğu nereye atılır?")
    await user.click(screen.getByRole("button", { name: "Uygun atık yolunu bul" }))

    expect(await screen.findByText("Organik atık")).toBeInTheDocument()
    expect(screen.getByText("Fruit and vegetable scraps belong in the Bonn biowaste collection.")).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "Kaynağı aç: bonnorange" })).toHaveAttribute(
      "href",
      "https://www.bonnorange.de/service/privatpersonen/abfaelle-tonnen-co/uebersicht",
    )

    const answerCall = fetchMock.mock.calls.find(([url]) => String(url).endsWith("/answer"))
    expect(answerCall?.[0]).toBe("/api/answer")
    expect(answerCall?.[1]?.method).toBe("POST")
    const formData = answerCall?.[1]?.body as FormData
    expect(formData.get("city")).toBe("bonn")
    expect(formData.get("language")).toBe("tr")
    expect(formData.get("question")).toBe("Muz kabuğu nereye atılır?")
  })

  it("renders a route-changing clarification without inventing a disposal route", async () => {
    const clarification: AnswerResponse = {
      ...answer("bonn", "en"),
      item: "clothes",
      route: "unknown",
      explanation: "The city's official source needs one more detail.",
      clarification_needed: true,
      clarification_question: "Are the textiles heavily soiled?",
      evidence: [
        {
          ...answer("bonn", "en").evidence[0],
          doc_id: "bonn-textiles",
          title: "Alttextilien",
          route: "textiles",
          excerpt: "Clean textiles can be collected separately.",
        },
      ],
    }
    createFetch(clarification)
    const user = userEvent.setup()
    render(<App />)

    await user.selectOptions(screen.getByLabelText("City"), "bonn")
    await user.type(screen.getByLabelText("What are you throwing away?"), "clothes")
    await user.click(screen.getByRole("button", { name: "Find the right route" }))

    expect(await screen.findByText("One detail can change the route")).toBeInTheDocument()
    expect(screen.getByText("Are the textiles heavily soiled?")).toBeInTheDocument()
    expect(screen.getByText("unknown")).toBeInTheDocument()
    expect(screen.queryByText("Textile collection")).not.toBeInTheDocument()
  })

  it("shows a clear error when the backend cannot be reached", async () => {
    const fetchMock = vi.fn<typeof fetch>().mockRejectedValue(new TypeError("fetch failed"))
    vi.stubGlobal("fetch", fetchMock)
    render(<App />)
    await waitFor(() => expect(screen.getAllByText("Service unavailable").length).toBeGreaterThan(0))

    await userEvent.type(screen.getByLabelText("What are you throwing away?"), "unknown item")
    await userEvent.click(screen.getByRole("button", { name: "Find the right route" }))

    expect(await screen.findByRole("alert")).toHaveTextContent("The WasteWise service is not reachable")
  })

  it("rejects a response grounded in another city", async () => {
    createFetch(answer("duesseldorf", "en"))
    const user = userEvent.setup({ applyAccept: false })
    render(<App />)

    await user.selectOptions(screen.getByLabelText("City"), "bonn")
    await user.type(screen.getByLabelText("What are you throwing away?"), "banana peel")
    await user.click(screen.getByRole("button", { name: "Find the right route" }))

    expect(await screen.findByRole("alert")).toHaveTextContent("city-mismatched answer")
    expect(screen.queryByText("Organic waste")).not.toBeInTheDocument()
  })

  it("shows a selected image preview and submits it as multipart form data", async () => {
    const fetchMock = createFetch()
    const user = userEvent.setup()
    render(<App />)

    const file = new File(["sample image bytes"], "banana.png", { type: "image/png" })
    await user.upload(screen.getByLabelText("Upload an image of the waste item"), file)
    expect(await screen.findByAltText("Selected waste item preview")).toBeInTheDocument()
    expect(screen.getByText("banana.png")).toBeInTheDocument()

    await user.click(screen.getByRole("button", { name: "Find the right route" }))
    await screen.findByText("Organic waste")

    const answerCall = fetchMock.mock.calls.find(([url]) => String(url).endsWith("/answer"))
    const formData = answerCall?.[1]?.body as FormData
    expect(formData.get("image")).toBeInstanceOf(File)
    expect((formData.get("image") as File).name).toBe("banana.png")
  })

  it("prevents unsupported image types from being submitted", async () => {
    const fetchMock = createFetch()
    const user = userEvent.setup({ applyAccept: false })
    render(<App />)

    const file = new File(["not an image"], "sample.txt", { type: "text/plain" })
    await user.upload(screen.getByLabelText("Upload an image of the waste item"), file)

    expect(screen.getByRole("alert")).toHaveTextContent("Choose a JPG, PNG, or WebP image")
    expect(screen.getByRole("button", { name: "Find the right route" })).toBeDisabled()
    expect(fetchMock.mock.calls.some(([url]) => String(url).endsWith("/answer"))).toBe(false)
  })
})
