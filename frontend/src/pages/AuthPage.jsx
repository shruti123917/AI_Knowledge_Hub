import { BookOpenCheck, BrainCircuit, FileText, Moon, Sparkles, Sun } from 'lucide-react'
import { AuthPromptCard } from '../components/AuthPromptCard'
import { useTheme } from '../context/ThemeContext'

export function AuthPage() {
  const { isDark, toggleTheme } = useTheme()

  return (
    <div className="bg-paper-dots relative flex min-h-screen items-center justify-center overflow-hidden bg-[#F7F5F0] px-6 py-12 text-slate-900">
      <button
        type="button"
        onClick={toggleTheme}
        aria-label={isDark ? 'Switch to light theme' : 'Switch to dark theme'}
        title={isDark ? 'Switch to light theme' : 'Switch to dark theme'}
        className="absolute right-5 top-5 z-20 rounded-lg border border-slate-200 bg-[#FCFBF8] p-2 text-slate-600 shadow-sm transition-colors hover:bg-slate-50 hover:text-slate-900"
      >
        {isDark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
      </button>
      {/* Soft ambient editorial glows */}
      <div
        aria-hidden="true"
        className="animate-float-slow pointer-events-none absolute -left-28 top-12 h-96 w-96 rounded-full bg-indigo-200/45 blur-3xl"
      />
      <div
        aria-hidden="true"
        className="animate-float-reverse pointer-events-none absolute -bottom-24 -right-24 h-96 w-96 rounded-full bg-[#DFD6C3]/65 blur-3xl"
      />

      <div className="relative z-10 mx-auto grid w-full max-w-5xl items-center gap-12 lg:grid-cols-12">
        {/* Left: Brand + Animated Visual Cards (minimal text) */}
        <section className="animate-fade-up flex flex-col items-center text-center lg:col-span-6 lg:items-start lg:text-left">
          <div className="inline-flex items-center gap-3 rounded-2xl border border-slate-200/80 bg-[#FCFBF8]/90 px-3.5 py-2 shadow-sm">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-white">
              <BrainCircuit className="h-5 w-5" />
            </div>
            <span className="font-serif text-lg font-semibold text-slate-900">
              AI Knowledge Hub
            </span>
          </div>

          <h1 className="mt-6 font-serif text-4xl font-semibold leading-[1.12] tracking-tight text-slate-900 sm:text-5xl">
            Read. Connect. Understand.
          </h1>

          {/* Animated floating UI preview cards */}
          <div className="animate-fade-up-delay-2 relative mt-9 hidden w-full max-w-md space-y-3.5 sm:block">
            <div className="animate-float-slow flex items-center justify-between rounded-2xl border border-slate-200 bg-[#FCFBF8] p-4 shadow-sm transition-transform duration-300 hover:scale-[1.02]">
              <div className="flex items-center gap-3">
                <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-50 text-indigo-700">
                  <FileText className="h-4 w-4" />
                </div>
                <div className="text-left">
                  <p className="text-xs font-semibold text-slate-900">Research_Paper.pdf</p>
                  <p className="text-[11px] text-slate-500">Page 4 · Cited</p>
                </div>
              </div>
              <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700">
                Indexed
              </span>
            </div>

            <div className="animate-float-reverse ml-6 flex items-center justify-between rounded-2xl border border-slate-200 bg-[#FCFBF8] p-4 shadow-sm transition-transform duration-300 hover:scale-[1.02]">
              <div className="flex items-center gap-3">
                <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-white">
                  <Sparkles className="h-4 w-4" />
                </div>
                <div className="text-left">
                  <p className="text-xs font-semibold text-slate-900">Ask in simple words</p>
                  <p className="text-[11px] text-slate-500">Grounded answers &amp; summaries</p>
                </div>
              </div>
              <BookOpenCheck className="h-4 w-4 text-indigo-600" />
            </div>

            <div className="rounded-2xl border border-slate-200 bg-[#F2EFE8]/90 px-4 py-3">
              <div className="flex items-center justify-between text-[11px] font-medium text-slate-600">
                <span>Study Mastery</span>
                <span className="font-semibold text-indigo-700">85%</span>
              </div>
              <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                <div className="h-full w-[85%] rounded-full bg-indigo-600 transition-all duration-700" />
              </div>
            </div>
          </div>
        </section>

        {/* Right: Sign In / Create Account Card */}
        <main className="flex justify-center lg:col-span-6 lg:justify-end">
          <AuthPromptCard />
        </main>
      </div>
    </div>
  )
}
