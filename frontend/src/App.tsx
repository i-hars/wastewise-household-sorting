import { useCallback, useEffect, useMemo, useState, type FormEvent } from "react"
import {
  ArrowDown,
  Check,
  CircleAlert,
  LoaderCircle,
  MapPin,
  Recycle,
  RotateCw,
  ShieldCheck,
  Sparkles,
} from "lucide-react"
import { ApiError, getServiceHealth, submitAnswer } from "./api"
import { ImageUploader } from "./components/ImageUploader"
import { ResultPanel } from "./components/ResultPanel"
import { copy } from "./i18n"
import type { AnswerResponse, City, Language, ServiceHealth } from "./types"

type ServiceState = "checking" | "online" | "offline"

function isLanguage(value: string): value is Language {
  return value === "en" || value === "de" || value === "tr"
}

function App() {
  const [city, setCity] = useState<City>("duesseldorf")
  const [language, setLanguage] = useState<Language>("en")
  const [question, setQuestion] = useState("")
  const [image, setImage] = useState<File | null>(null)
  const [answer, setAnswer] = useState<AnswerResponse | null>(null)
  const [service, setService] = useState<ServiceHealth | null>(null)
  const [serviceState, setServiceState] = useState<ServiceState>("checking")
  const [loading, setLoading] = useState(false)
  const [imageError, setImageError] = useState<string | null>(null)
  const [requestError, setRequestError] = useState<string | null>(null)
  const t = useMemo(() => copy[language], [language])

  const checkService = useCallback(async () => {
    setServiceState("checking")
    const controller = new AbortController()
    const timeout = window.setTimeout(() => controller.abort(), 8_000)
    try {
      const health = await getServiceHealth(controller.signal)
      setService(health)
      setServiceState("online")
    } catch {
      setService(null)
      setServiceState("offline")
    } finally {
      window.clearTimeout(timeout)
    }
  }, [])

  useEffect(() => {
    let active = true
    const controller = new AbortController()
    const timeout = window.setTimeout(() => controller.abort(), 8_000)
    getServiceHealth(controller.signal)
      .then((health) => {
        if (!active) return
        setService(health)
        setServiceState("online")
      })
      .catch(() => {
        if (!active) return
        setService(null)
        setServiceState("offline")
      })
      .finally(() => window.clearTimeout(timeout))
    return () => {
      active = false
      controller.abort()
      window.clearTimeout(timeout)
    }
  }, [])

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setRequestError(null)
    setAnswer(null)

    if (!question.trim() && !image) {
      setRequestError(t.needItemOrImage)
      return
    }

    setLoading(true)
    try {
      const result = await submitAnswer({ question, city, language, image })
      setAnswer(result)
    } catch (error) {
      setRequestError(error instanceof ApiError ? error.message : t.requestError)
    } finally {
      setLoading(false)
    }
  }

  function changeCity(value: string) {
    if (value !== "duesseldorf" && value !== "bonn") return
    setCity(value)
    setAnswer(null)
    setRequestError(null)
  }

  function changeLanguage(value: string) {
    if (!isLanguage(value)) return
    setLanguage(value)
    setAnswer(null)
    setRequestError(null)
  }

  const serviceLabel =
    serviceState === "checking"
      ? t.serviceChecking
      : serviceState === "online"
        ? t.serviceOnline
        : t.serviceOffline

  return (
    <div className="min-h-screen bg-[#f5f8f3] text-slate-900">
      <header className="border-b border-emerald-950/10 bg-white/90">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-4 py-4 sm:px-7 lg:px-10">
          <a aria-label="WasteWise home" className="flex items-center gap-3" href="/">
            <span className="grid size-11 place-items-center rounded-2xl bg-emerald-800 text-white shadow-sm">
              <Recycle aria-hidden="true" size={23} strokeWidth={2.2} />
            </span>
            <span>
              <span className="block text-lg font-extrabold tracking-tight text-slate-950">
                WasteWise
              </span>
              <span className="hidden text-xs text-slate-500 sm:block">{t.tagline}</span>
            </span>
          </a>

          <div className="flex items-center gap-2">
            <div
              aria-live="polite"
              className={`hidden items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium sm:flex ${
                serviceState === "online"
                  ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                  : serviceState === "offline"
                    ? "border-rose-200 bg-rose-50 text-rose-800"
                    : "border-slate-200 bg-slate-50 text-slate-600"
              }`}
            >
              <span
                aria-hidden="true"
                className={`size-2 rounded-full ${
                  serviceState === "online"
                    ? "bg-emerald-500"
                    : serviceState === "offline"
                      ? "bg-rose-500"
                      : "animate-pulse bg-slate-400"
                }`}
              />
              {serviceLabel}
              {service && (
                <span className="text-emerald-700/80">
                  · {service.knowledge_records} {t.records}
                </span>
              )}
            </div>
            <button
              aria-label={t.checkService}
              className="grid size-10 place-items-center rounded-xl border border-slate-200 bg-white text-slate-600 transition hover:border-emerald-300 hover:text-emerald-800 focus-visible:outline focus-visible:outline-2 focus-visible:outline-emerald-700 disabled:opacity-50"
              disabled={serviceState === "checking"}
              onClick={() => void checkService()}
              type="button"
            >
              {serviceState === "checking" ? (
                <LoaderCircle aria-hidden="true" className="animate-spin" size={17} />
              ) : serviceState === "online" ? (
                <Check aria-hidden="true" size={17} />
              ) : (
                <RotateCw aria-hidden="true" size={17} />
              )}
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 pb-12 pt-8 sm:px-7 sm:pt-12 lg:px-10 lg:pt-16">
        <div className="mb-8 grid gap-6 lg:mb-10 lg:grid-cols-[1fr_auto] lg:items-end">
          <div className="max-w-3xl">
            <p className="inline-flex items-center gap-2 rounded-full border border-emerald-200 bg-white px-3 py-1.5 text-[0.68rem] font-bold tracking-[0.16em] text-emerald-800 shadow-sm">
              <Sparkles aria-hidden="true" size={13} />
              {t.eyebrow}
            </p>
            <h1 className="mt-5 max-w-2xl text-4xl font-extrabold leading-[1.08] tracking-tight text-slate-950 sm:text-5xl lg:text-[3.55rem]">
              {t.headline}
            </h1>
            <p className="mt-4 max-w-2xl text-base leading-7 text-slate-600 sm:text-lg">
              {t.intro}
            </p>
          </div>
          <div className="hidden items-center gap-2 text-sm font-medium text-emerald-800 lg:flex">
            <MapPin aria-hidden="true" size={17} />
            Düsseldorf · Bonn
          </div>
        </div>

        <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,0.95fr)_minmax(0,1.05fr)] lg:gap-6">
          <section className="rounded-3xl border border-slate-200 bg-white p-5 shadow-sm sm:p-7">
            <div className="flex items-start gap-3">
              <div className="grid size-10 shrink-0 place-items-center rounded-xl bg-emerald-100 text-emerald-800">
                <Recycle aria-hidden="true" size={19} />
              </div>
              <div>
                <h2 className="text-lg font-bold text-slate-900">{t.inputTitle}</h2>
                <p className="mt-1 text-sm leading-5 text-slate-500">{t.inputSubtitle}</p>
              </div>
            </div>

            <form className="mt-6 space-y-5" onSubmit={handleSubmit}>
              <div className="grid gap-4 sm:grid-cols-2">
                <div>
                  <label className="mb-2 block text-sm font-semibold text-slate-700" htmlFor="city-select">
                    {t.city}
                  </label>
                  <select
                    className="h-12 w-full rounded-xl border border-slate-300 bg-white px-3.5 text-sm text-slate-800 outline-none transition focus:border-emerald-600 focus:ring-2 focus:ring-emerald-100"
                    disabled={loading}
                    id="city-select"
                    onChange={(event) => changeCity(event.target.value)}
                    value={city}
                  >
                    {(["duesseldorf", "bonn"] as const).map((option) => (
                      <option key={option} value={option}>
                        {t.cityOptions[option]}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="mb-2 block text-sm font-semibold text-slate-700" htmlFor="answer-language">
                    {t.language}
                  </label>
                  <select
                    className="h-12 w-full rounded-xl border border-slate-300 bg-white px-3.5 text-sm text-slate-800 outline-none transition focus:border-emerald-600 focus:ring-2 focus:ring-emerald-100"
                    disabled={loading}
                    id="answer-language"
                    onChange={(event) => changeLanguage(event.target.value)}
                    value={language}
                  >
                    {(["en", "de", "tr"] as const).map((option) => (
                      <option key={option} value={option}>
                        {t.languageOptions[option]}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div>
                <label className="mb-1.5 block text-sm font-semibold text-slate-700" htmlFor="waste-question">
                  {t.itemLabel}
                </label>
                <p className="mb-2 text-xs leading-5 text-slate-500" id="question-hint">
                  {t.itemHint}
                </p>
                <textarea
                  aria-describedby="question-hint"
                  className="min-h-28 w-full resize-y rounded-xl border border-slate-300 bg-white px-3.5 py-3 text-sm leading-6 text-slate-800 outline-none transition placeholder:text-slate-400 focus:border-emerald-600 focus:ring-2 focus:ring-emerald-100 disabled:bg-slate-50"
                  disabled={loading}
                  id="waste-question"
                  maxLength={1000}
                  onChange={(event) => {
                    setQuestion(event.target.value)
                    setAnswer(null)
                    if (requestError) setRequestError(null)
                  }}
                  placeholder={t.itemPlaceholder}
                  value={question}
                />
              </div>

              <ImageUploader
                copy={t}
                disabled={loading}
                image={image}
                onImageChange={(file) => {
                  setImage(file)
                  setAnswer(null)
                }}
                onValidationError={setImageError}
              />

              {imageError && (
                <p className="flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 p-3 text-sm leading-5 text-rose-800" role="alert">
                  <CircleAlert aria-hidden="true" className="mt-0.5 shrink-0" size={17} />
                  {imageError}
                </p>
              )}
              {requestError && (
                <p className="flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 p-3 text-sm leading-5 text-rose-800" role="alert">
                  <CircleAlert aria-hidden="true" className="mt-0.5 shrink-0" size={17} />
                  {requestError}
                </p>
              )}

              <button
                className="group flex min-h-12 w-full items-center justify-center gap-2 rounded-xl bg-emerald-800 px-5 py-3 text-sm font-bold text-white shadow-sm transition hover:bg-emerald-900 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-emerald-800 disabled:cursor-not-allowed disabled:bg-emerald-800/60"
                disabled={loading || (!question.trim() && !image)}
                type="submit"
              >
                {loading ? (
                  <>
                    <LoaderCircle aria-hidden="true" className="animate-spin" size={18} />
                    {t.classifying}
                  </>
                ) : (
                  <>
                    {t.classify}
                    <ArrowDown aria-hidden="true" className="rotate-[-90deg] transition-transform group-hover:translate-x-0.5" size={17} />
                  </>
                )}
              </button>
              <p aria-live="polite" className="sr-only" role="status">
                {loading ? t.classifying : ""}
              </p>
            </form>

            <div className="mt-5 flex items-start gap-2 border-t border-slate-100 pt-4 text-xs leading-5 text-slate-500">
              <ShieldCheck aria-hidden="true" className="mt-0.5 shrink-0 text-emerald-700" size={15} />
              <p>{t.privacyNote}</p>
            </div>
          </section>

          <ResultPanel answer={answer} copy={t} />
        </div>

        <footer className="mt-8 flex flex-col gap-2 border-t border-emerald-950/10 pt-5 text-xs leading-5 text-slate-500 sm:flex-row sm:items-center sm:justify-between">
          <span>WasteWise · Düsseldorf &amp; Bonn</span>
          <span>{serviceState === "offline" ? t.serviceOffline : t.disclaimer}</span>
        </footer>
      </main>
    </div>
  )
}

export default App
