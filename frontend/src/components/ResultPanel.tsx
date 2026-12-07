import { ArrowUpRight, CircleAlert, CircleHelp, CircleCheck, ExternalLink, ShieldCheck } from "lucide-react"
import type { Copy } from "../i18n"
import type { AnswerResponse } from "../types"

interface ResultPanelProps {
  answer: AnswerResponse | null
  copy: Copy
}

export function ResultPanel({ answer, copy }: ResultPanelProps) {
  const isClarification = answer?.clarification_needed === true
  const isUnknown = answer?.route === "unknown" && !isClarification
  const stateLabel = !answer
    ? null
    : isClarification
      ? copy.clarification
      : isUnknown
        ? copy.unknown
        : copy.resolved
  const StateIcon = isClarification ? CircleHelp : isUnknown ? CircleAlert : CircleCheck
  const stateColor = isClarification
    ? "border-amber-200 bg-amber-50 text-amber-900"
    : isUnknown
      ? "border-slate-200 bg-slate-100 text-slate-700"
      : "border-emerald-200 bg-emerald-50 text-emerald-900"

  return (
    <section
      aria-busy="false"
      aria-labelledby="result-heading"
      aria-live="polite"
      className="min-h-[25rem] rounded-3xl border border-slate-200 bg-white p-5 shadow-sm sm:p-7"
    >
      <div className="flex items-start justify-between gap-4">
        <div>
          <p className="text-xs font-bold uppercase tracking-[0.16em] text-emerald-700">
            WasteWise
          </p>
          <h2 className="mt-2 text-xl font-bold tracking-tight text-slate-900" id="result-heading">
            {copy.resultTitle}
          </h2>
        </div>
        {answer && (
          <div className="grid size-11 shrink-0 place-items-center rounded-2xl bg-emerald-50 text-emerald-700">
            <ShieldCheck aria-hidden="true" size={21} />
          </div>
        )}
      </div>

      {!answer ? (
        <div className="mt-8 rounded-2xl border border-dashed border-slate-200 bg-slate-50/70 px-5 py-8 text-center">
          <div className="mx-auto grid size-12 place-items-center rounded-2xl bg-white text-slate-400 shadow-sm">
            <CircleHelp aria-hidden="true" size={23} />
          </div>
          <h3 className="mt-4 font-semibold text-slate-800">{copy.emptyTitle}</h3>
          <p className="mx-auto mt-2 max-w-xs text-sm leading-6 text-slate-500">{copy.emptyText}</p>
        </div>
      ) : (
        <div className="mt-6">
          <div className={`flex items-start gap-3 rounded-2xl border p-4 ${stateColor}`}>
            <StateIcon aria-hidden="true" className="mt-0.5 shrink-0" size={19} />
            <p className="text-sm font-semibold leading-6">{stateLabel}</p>
          </div>

          <dl className="mt-6 space-y-5">
            <div>
              <dt className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                {copy.item}
              </dt>
              <dd className="mt-1 break-words text-lg font-semibold text-slate-900">{answer.item}</dd>
            </div>

            <div>
              <dt className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                {copy.route}
              </dt>
              <dd className="mt-2">
                <span
                  className={`inline-flex flex-wrap items-center gap-x-2 gap-y-1 rounded-xl px-3.5 py-2.5 font-semibold ${
                    answer.route === "unknown"
                      ? "bg-slate-100 text-slate-700"
                      : "bg-emerald-100 text-emerald-950"
                  }`}
                >
                  {copy.routeNames[answer.route]}
                  <code className="rounded bg-white/70 px-1.5 py-0.5 text-xs font-medium text-slate-600">
                    {answer.route}
                  </code>
                </span>
              </dd>
            </div>

            <div>
              <dt className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                {copy.explanation}
              </dt>
              <dd className="mt-1 text-sm leading-6 text-slate-700">{answer.explanation}</dd>
            </div>

            {isClarification && answer.clarification_question && (
              <div className="rounded-2xl border border-amber-200 bg-amber-50 p-4">
                <dt className="text-xs font-bold uppercase tracking-wide text-amber-800">
                  {copy.clarificationQuestion}
                </dt>
                <dd className="mt-1 text-sm font-medium leading-6 text-amber-950">
                  {answer.clarification_question}
                </dd>
              </div>
            )}

            {answer.evidence.map((evidence) => (
              <div className="border-t border-slate-100 pt-5" key={evidence.doc_id}>
                <dt className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                  <ShieldCheck aria-hidden="true" className="text-emerald-700" size={15} />
                  {copy.officialGuidance}
                </dt>
                <dd className="mt-2 rounded-xl bg-slate-50 p-3.5 text-sm leading-6 text-slate-700">
                  {evidence.excerpt}
                </dd>
                <dd className="mt-3">
                  <a
                    aria-label={`${copy.openSource}: ${evidence.source_name}`}
                    className="group inline-flex items-start gap-2 rounded-lg text-sm font-semibold text-emerald-800 underline decoration-emerald-300 underline-offset-4 hover:text-emerald-950 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-emerald-700"
                    href={evidence.source_url}
                    rel="noopener noreferrer"
                    target="_blank"
                  >
                    <span>
                      <span className="block text-xs font-medium text-slate-500">{copy.source}</span>
                      <span>{evidence.source_name}: {evidence.title}</span>
                    </span>
                    <ExternalLink aria-hidden="true" className="mt-0.5 shrink-0" size={15} />
                  </a>
                </dd>
              </div>
            ))}

            {answer.evidence.length === 0 && (
              <p className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-sm text-slate-600">
                {copy.noSource}
              </p>
            )}
          </dl>
        </div>
      )}

      <div className="mt-6 flex items-start gap-2 border-t border-slate-100 pt-4 text-xs leading-5 text-slate-500">
        <ArrowUpRight aria-hidden="true" className="mt-0.5 shrink-0 text-emerald-700" size={15} />
        <p>{copy.safetyNote}</p>
      </div>
    </section>
  )
}
