import { Link } from "@tanstack/react-router";
import { Activity, ArrowLeft } from "lucide-react";
import { useTranslation } from "react-i18next";

type AppHeaderProps = {
  backTo?: "/" | "/predict";
  backLabel?: string;
  actionTo?: "/predict";
  actionLabel?: string;
};

export function AppHeader({ backTo, backLabel, actionTo, actionLabel }: AppHeaderProps) {
  const { i18n } = useTranslation();
  const isTelugu = (i18n?.language ?? "en").toLowerCase().startsWith("te");

  return (
    <header className="sticky top-0 z-20 border-b border-border bg-card/95 backdrop-blur">
      <div className="max-w-5xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
        <div className="flex items-center gap-3 min-w-0">
          {backTo ? (
            <Link
              to={backTo}
              className="inline-flex items-center gap-1.5 text-sm font-medium text-muted-foreground hover:text-foreground transition-colors"
            >
              <ArrowLeft className="h-4 w-4 shrink-0" />
              <span className="truncate">{backLabel}</span>
            </Link>
          ) : (
            <Link to="/" className="flex items-center gap-2.5">
              <div className="h-8 w-8 rounded-lg bg-primary text-primary-foreground grid place-items-center shrink-0">
                <Activity className="h-4 w-4" />
              </div>
              <span className="font-semibold tracking-tight text-foreground">MelioPredict</span>
            </Link>
          )}
        </div>

        <div className="flex items-center gap-3 shrink-0">
          {backTo && (
            <Link to="/" className="hidden sm:flex items-center gap-2 mr-1">
              <div className="h-7 w-7 rounded-md bg-primary text-primary-foreground grid place-items-center">
                <Activity className="h-3.5 w-3.5" />
              </div>
              <span className="text-sm font-semibold text-foreground">MelioPredict</span>
            </Link>
          )}

          <div
            className="inline-flex items-center rounded-lg border border-border bg-muted/60 p-0.5 text-xs font-medium"
            role="group"
            aria-label="Language"
          >
            <button
              type="button"
              onClick={() => i18n.changeLanguage("en")}
              className={`px-2.5 py-1 rounded-md transition-colors ${
                !isTelugu
                  ? "bg-card text-foreground shadow-xs"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              EN
            </button>
            <button
              type="button"
              onClick={() => i18n.changeLanguage("te")}
              className={`px-2.5 py-1 rounded-md transition-colors ${
                isTelugu
                  ? "bg-card text-foreground shadow-xs"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              తెలుగు
            </button>
          </div>

          {actionTo && actionLabel && (
            <Link
              to={actionTo}
              className="inline-flex items-center rounded-lg bg-primary px-3.5 py-1.5 text-xs sm:text-sm font-medium text-primary-foreground hover:opacity-95 transition"
            >
              {actionLabel}
            </Link>
          )}
        </div>
      </div>
    </header>
  );
}
