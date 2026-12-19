import "../i18n";
import { useTranslation } from "react-i18next";
import { createFileRoute, Link } from "@tanstack/react-router";
import { ArrowRight, ClipboardList, Image as ImageIcon, ShieldCheck, Stethoscope } from "lucide-react";
import { AppHeader } from "@/components/AppHeader";

export const Route = createFileRoute("/")({
  component: Home,
});

function Home() {
  const { t } = useTranslation();

  return (
    <div className="min-h-screen flex flex-col bg-background">
      <AppHeader actionTo="/predict" actionLabel={t("startPrediction")} />

      <main className="flex-1">
        {/* Clean Clinical Hero */}
        <section className="border-b border-border" style={{ background: "var(--gradient-hero)" }}>
          <div className="max-w-4xl mx-auto px-4 sm:px-6 py-16 sm:py-24 text-center">
            <div className="inline-flex items-center gap-2 rounded-full border border-border bg-card px-3.5 py-1 text-xs font-medium text-muted-foreground mb-6">
              <ShieldCheck className="h-3.5 w-3.5 text-primary" />
              {t("aiPowered")}
            </div>

            <h1 className="text-3xl sm:text-5xl font-bold tracking-tight text-foreground leading-tight">
              {t("title")}
            </h1>

            <p className="mt-5 text-base sm:text-lg text-muted-foreground max-w-2xl mx-auto leading-relaxed">
              {t("description")}
            </p>

            <div className="mt-9 flex flex-col sm:flex-row items-center justify-center gap-3">
              <Link
                to="/predict"
                className="inline-flex items-center gap-2 rounded-lg bg-primary text-primary-foreground px-6 py-3 text-sm sm:text-base font-semibold shadow-sm hover:opacity-95 transition"
              >
                <Stethoscope className="h-4 w-4" />
                {t("startPrediction")}
                <ArrowRight className="h-4 w-4" />
              </Link>
            </div>
          </div>
        </section>

        {/* Simple 3-Step Workflow Overview */}
        <section className="max-w-5xl mx-auto px-4 sm:px-6 py-14">
          <div className="grid sm:grid-cols-3 gap-5">
            <div className="rounded-xl border border-border bg-card p-6" style={{ boxShadow: "var(--shadow-medical)" }}>
              <div className="h-9 w-9 rounded-lg bg-accent text-accent-foreground grid place-items-center mb-4">
                <ClipboardList className="h-4 w-4" />
              </div>
              <p className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">Step 01</p>
              <h2 className="mt-1 text-base font-semibold text-foreground">{t("symptoms")} & {t("exposureHistory")}</h2>
              <p className="mt-1.5 text-sm text-muted-foreground leading-relaxed">
                {t("riskAssessmentDesc")}
              </p>
            </div>

            <div className="rounded-xl border border-border bg-card p-6" style={{ boxShadow: "var(--shadow-medical)" }}>
              <div className="h-9 w-9 rounded-lg bg-accent text-accent-foreground grid place-items-center mb-4">
                <ImageIcon className="h-4 w-4" />
              </div>
              <p className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">Step 02</p>
              <h2 className="mt-1 text-base font-semibold text-foreground">{t("uploadImage")}</h2>
              <p className="mt-1.5 text-sm text-muted-foreground leading-relaxed">
                {t("imageAnalysisDesc")}
              </p>
            </div>

            <div className="rounded-xl border border-border bg-card p-6" style={{ boxShadow: "var(--shadow-medical)" }}>
              <div className="h-9 w-9 rounded-lg bg-accent text-accent-foreground grid place-items-center mb-4">
                <Stethoscope className="h-4 w-4" />
              </div>
              <p className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">Step 03</p>
              <h2 className="mt-1 text-base font-semibold text-foreground">{t("combinedRiskScore")}</h2>
              <p className="mt-1.5 text-sm text-muted-foreground leading-relaxed">
                {t("multimodalMode")}
              </p>
            </div>
          </div>
        </section>
      </main>

      <footer className="border-t border-border bg-card/60">
        <div className="max-w-5xl mx-auto px-4 sm:px-6 py-5 text-xs text-muted-foreground text-center">
          {t("experimentalDisclaimer")}
        </div>
      </footer>
    </div>
  );
}
