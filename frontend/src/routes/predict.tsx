import "../i18n";
import { useTranslation } from "react-i18next";
import { createFileRoute, useNavigate } from "@tanstack/react-router";
import { useState } from "react";
import {
  Loader2,
  Stethoscope,
  Sparkles,
  CheckCircle2,
  AlertCircle,
  Upload,
  X,
} from "lucide-react";
import { AppHeader } from "@/components/AppHeader";
import {
  computeMultimodalScore,
  type ClinicalPredictionResponse,
  type ImagePredictionResult,
  type MultimodalAssessment,
} from "@/lib/prediction";

const RENDER_API_URL = "https://meliopredict-backend-sl8x.onrender.com";

type MultimodalApiResponse = {
  clinical_result: ClinicalPredictionResponse;
  image_result: ImagePredictionResult | null;
  multimodal: MultimodalAssessment;
};

export const Route = createFileRoute("/predict")({
  head: () => ({
    meta: [
      { title: "Risk Assessment — MelioPredict" },
      {
        name: "description",
        content: "Enter symptoms, medical history and exposure factors to assess Melioidosis risk.",
      },
    ],
  }),
  component: PredictPage,
});

const SYMPTOMS = [
  ["fever", "fever"],
  ["weakness", "weakness"],
  ["skinRedness", "skinRedness"],
  ["skinSwelling", "skinSwelling"],
  ["skinUlcer", "skinUlcer"],
  ["jointPain", "jointPain"],
  ["difficultyMoving", "difficultyMoving"],
  ["persistentCough", "persistentCough"],
] as const;

const HISTORY = [
  ["diabetes", "diabetes"],
  ["kidneyDisease", "kidneyDisease"],
  ["lungDisease", "lungDisease"],
  ["immuneDisorder", "immuneDisorder"],
] as const;

const EXPOSURE = [
  ["soilContact", "soilContact"],
  ["floodWater", "floodWater"],
  ["farmingActivity", "farmingActivity"],
  ["openWound", "openWound"],
  ["rainExposure", "rainExposure"],
] as const;

function getApiBaseUrl(): string {
  if (typeof window !== "undefined") {
    if (window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1") {
      return "http://127.0.0.1:8000";
    }
  }
  return RENDER_API_URL;
}

async function fetchWithFallback(path: string, init: RequestInit): Promise<Response> {
  const apiBase = getApiBaseUrl();
  try {
    const res = await fetch(`${apiBase}${path}`, init);
    if (!res.ok) {
      const errData = (await res.json().catch(() => ({}))) as { detail?: string };
      throw new Error(errData.detail || `Server responded with status ${res.status}`);
    }
    return res;
  } catch (err) {
    if (apiBase !== RENDER_API_URL) {
      const fallbackRes = await fetch(`${RENDER_API_URL}${path}`, init);
      if (!fallbackRes.ok) {
        const errData = (await fallbackRes.json().catch(() => ({}))) as { detail?: string };
        throw new Error(
          errData.detail || `Fallback server responded with status ${fallbackRes.status}`,
        );
      }
      return fallbackRes;
    }
    throw err;
  }
}

function PredictPage() {
  const { t } = useTranslation();
  const [image, setImage] = useState<File | null>(null);
  const [imagePreviewUrl, setImagePreviewUrl] = useState<string | null>(null);
  const [imageResult, setImageResult] = useState<ImagePredictionResult | null>(null);
  const [analyzingImage, setAnalyzingImage] = useState(false);
  const [imageError, setImageError] = useState<string | null>(null);

  const navigate = useNavigate();
  const [age, setAge] = useState<number | "">("");
  const [gender, setGender] = useState<"male" | "female">("male");
  const [symptoms, setSymptoms] = useState<Record<string, boolean>>({});
  const [history, setHistory] = useState<Record<string, boolean>>({});
  const [exposure, setExposure] = useState<Record<string, boolean>>({});
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const toggle = (
    setter: React.Dispatch<React.SetStateAction<Record<string, boolean>>>,
    key: string,
  ) => setter((s) => ({ ...s, [key]: !s[key] }));

  const setSelectedFile = (file: File | null) => {
    setImageResult(null);
    setImageError(null);
    if (file) {
      setImage(file);
      const reader = new FileReader();
      reader.onload = () => setImagePreviewUrl(reader.result as string);
      reader.readAsDataURL(file);
    } else {
      setImage(null);
      setImagePreviewUrl(null);
    }
  };

  const handleImageChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    setSelectedFile(e.target.files?.[0] ?? null);
  };

  const handleAnalyzeImageOnly = async () => {
    if (!image) return;
    setAnalyzingImage(true);
    setImageError(null);
    setImageResult(null);

    const formData = new FormData();
    formData.append("file", image);

    try {
      const res = await fetchWithFallback("/predict-image", {
        method: "POST",
        body: formData,
      });
      const data = (await res.json()) as ImagePredictionResult;
      setImageResult(data);
    } catch (err) {
      setImageError(
        err instanceof Error
          ? `Image analysis error: ${err.message}`
          : "Could not reach image classification endpoint.",
      );
    } finally {
      setAnalyzingImage(false);
    }
  };

  const onSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);

    if (age === "" || Number.isNaN(Number(age)) || Number(age) < 0 || Number(age) > 120) {
      setError("Please enter a valid age between 0 and 120.");
      return;
    }

    const payload = {
      fever: symptoms.fever ? 1 : 0,
      weakness: symptoms.weakness ? 1 : 0,
      skin_redness: symptoms.skinRedness ? 1 : 0,
      skin_swelling: symptoms.skinSwelling ? 1 : 0,
      skin_ulcer: symptoms.skinUlcer ? 1 : 0,
      joint_pain: symptoms.jointPain ? 1 : 0,
      difficulty_moving: symptoms.difficultyMoving ? 1 : 0,
      persistent_cough: symptoms.persistentCough ? 1 : 0,

      diabetes: history.diabetes ? 1 : 0,
      kidney_disease: history.kidneyDisease ? 1 : 0,
      lung_disease: history.lungDisease ? 1 : 0,
      immune_disorder: history.immuneDisorder ? 1 : 0,

      soil_contact: exposure.soilContact ? 1 : 0,
      flood_water: exposure.floodWater ? 1 : 0,
      farming_activity: exposure.farmingActivity ? 1 : 0,
      open_wound: exposure.openWound ? 1 : 0,
      rain_exposure: exposure.rainExposure ? 1 : 0,

      age: Number(age),
      gender: gender === "male" ? 1 : 0,
    };

    setSubmitting(true);

    try {
      let tabularData: ClinicalPredictionResponse | null = null;
      let dlImageResult: ImagePredictionResult | null = imageResult;
      let multimodalData: MultimodalAssessment | null = null;
      let imgFailureMessage: string | null = null;

      if (!dlImageResult) {
        try {
          const apiBase = getApiBaseUrl();
          const mmForm = new FormData();
          mmForm.append("patient_json", JSON.stringify(payload));
          if (image) {
            mmForm.append("file", image);
          }
          const mmRes = await fetch(`${apiBase}/predict-multimodal`, {
            method: "POST",
            body: mmForm,
          });
          if (mmRes.ok) {
            const mmJson = (await mmRes.json()) as MultimodalApiResponse;
            tabularData = mmJson.clinical_result;
            dlImageResult = mmJson.image_result;
            multimodalData = mmJson.multimodal;
          }
        } catch {
          // Fall back cleanly to separate /predict + /predict-image endpoints
        }
      }

      if (!tabularData) {
        const res = await fetchWithFallback("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        tabularData = (await res.json()) as ClinicalPredictionResponse;

        if (image && !dlImageResult) {
          try {
            const imgFormData = new FormData();
            imgFormData.append("file", image);
            const imgRes = await fetchWithFallback("/predict-image", {
              method: "POST",
              body: imgFormData,
            });
            dlImageResult = (await imgRes.json()) as ImagePredictionResult;
          } catch (imgErr) {
            imgFailureMessage =
              imgErr instanceof Error
                ? imgErr.message
                : "Could not reach skin-lesion analysis endpoint.";
          }
        }

        multimodalData = computeMultimodalScore(
          tabularData,
          dlImageResult,
          Boolean(payload.skin_ulcer),
        );
      }

      sessionStorage.setItem("melio_result", JSON.stringify(tabularData));
      sessionStorage.setItem("melio_multimodal", JSON.stringify(multimodalData));
      sessionStorage.setItem(
        "melio_input",
        JSON.stringify({
          ...payload,
          imageUploaded: !!image,
          imageName: image ? image.name : "",
        }),
      );

      if (dlImageResult) {
        sessionStorage.setItem("melio_image_result", JSON.stringify(dlImageResult));
      } else {
        sessionStorage.removeItem("melio_image_result");
      }

      if (imgFailureMessage) {
        sessionStorage.setItem("melio_image_error", imgFailureMessage);
      } else {
        sessionStorage.removeItem("melio_image_error");
      }

      if (imagePreviewUrl) {
        sessionStorage.setItem("melio_image_data", imagePreviewUrl);
      } else {
        sessionStorage.removeItem("melio_image_data");
      }

      navigate({ to: "/result" });
    } catch (err) {
      setError(
        err instanceof Error
          ? `Could not reach prediction server: ${err.message}`
          : "Could not reach prediction server.",
      );
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="min-h-screen bg-background">
      <AppHeader backTo="/" backLabel="Home" />

      <form onSubmit={onSubmit} className="max-w-3xl mx-auto px-4 sm:px-6 py-8 sm:py-10 space-y-5">
        <div className="mb-2">
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-foreground">
            {t("riskAssessment")}
          </h1>
          <p className="mt-1.5 text-sm sm:text-base text-muted-foreground">
            {t("riskAssessmentDesc")}
          </p>
        </div>

        <Section step="01" title={t("personalInformation")}>
          <div className="grid sm:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-medium uppercase tracking-wide text-muted-foreground mb-1.5">
                {t("age")}
              </label>
              <input
                type="number"
                required
                min={0}
                max={120}
                value={age}
                onChange={(e) => setAge(e.target.value === "" ? "" : Number(e.target.value))}
                className="w-full rounded-lg border border-input bg-background px-3 py-2 text-sm text-foreground focus:outline-none focus:ring-2 focus:ring-ring"
                placeholder="e.g. 42"
              />
            </div>

            <div>
              <label className="block text-xs font-medium uppercase tracking-wide text-muted-foreground mb-1.5">
                {t("gender")}
              </label>
              <div className="grid grid-cols-2 gap-2">
                {(["male", "female"] as const).map((g) => (
                  <button
                    type="button"
                    key={g}
                    onClick={() => setGender(g)}
                    className={`rounded-lg border px-3 py-2 text-sm font-medium capitalize transition-colors ${
                      gender === g
                        ? "border-primary bg-primary text-primary-foreground"
                        : "border-input bg-background text-foreground hover:bg-muted/60"
                    }`}
                  >
                    {t(g)}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </Section>

        <Section step="02" title={t("symptoms")}>
          <CheckGrid items={SYMPTOMS} state={symptoms} onToggle={(k) => toggle(setSymptoms, k)} />
        </Section>

        <Section step="03" title={t("medicalHistory")}>
          <CheckGrid items={HISTORY} state={history} onToggle={(k) => toggle(setHistory, k)} />
        </Section>

        <Section step="04" title={t("exposureHistory")}>
          <CheckGrid items={EXPOSURE} state={exposure} onToggle={(k) => toggle(setExposure, k)} />
        </Section>

        <Section step="05" title={t("uploadImage")}>
          {!imagePreviewUrl ? (
            <label className="flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-input bg-muted/25 px-6 py-8 text-center cursor-pointer hover:border-primary/60 hover:bg-muted/40 transition-colors">
              <div className="h-10 w-10 rounded-full bg-accent text-accent-foreground grid place-items-center mb-3">
                <Upload className="h-4 w-4" />
              </div>
              <span className="text-sm font-medium text-foreground">
                Click to select a skin lesion image
              </span>
              <span className="text-xs text-muted-foreground mt-1">
                JPEG, PNG, or WEBP (optional, max 10 MB)
              </span>
              <input
                type="file"
                accept="image/*"
                capture="environment"
                onChange={handleImageChange}
                className="sr-only"
              />
            </label>
          ) : (
            <div className="rounded-xl border border-border bg-muted/20 p-4">
              <div className="flex flex-col sm:flex-row gap-4 items-start">
                <img
                  src={imagePreviewUrl}
                  alt="Skin Lesion Preview"
                  className="w-36 h-36 object-cover rounded-lg border shrink-0"
                />

                <div className="flex-1 min-w-0 space-y-2.5">
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-center gap-1.5 text-sm font-medium text-emerald-700 truncate">
                      <CheckCircle2 className="h-4 w-4 shrink-0" />
                      <span className="truncate">{image?.name}</span>
                    </div>
                    <button
                      type="button"
                      onClick={() => setSelectedFile(null)}
                      className="text-muted-foreground hover:text-foreground p-1 rounded-md hover:bg-muted"
                      aria-label="Remove image"
                    >
                      <X className="h-4 w-4" />
                    </button>
                  </div>

                  <p className="text-xs text-muted-foreground leading-relaxed">
                    {t("imageAnalysisDesc")}
                  </p>

                  <button
                    type="button"
                    onClick={handleAnalyzeImageOnly}
                    disabled={analyzingImage}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-primary/40 bg-card text-primary hover:bg-accent/50 px-3 py-1.5 text-xs font-medium transition disabled:opacity-60"
                  >
                    {analyzingImage ? (
                      <>
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        {t("analyzingImage")}
                      </>
                    ) : (
                      <>
                        <Sparkles className="h-3.5 w-3.5" />
                        {t("analyzeImageNow")}
                      </>
                    )}
                  </button>

                  {imageError && (
                    <div className="rounded-lg border border-destructive/30 bg-destructive/5 p-2.5 text-xs text-destructive flex items-center gap-2">
                      <AlertCircle className="h-4 w-4 shrink-0" />
                      <span>{imageError}</span>
                    </div>
                  )}

                  {imageResult && (
                    <div className="p-2.5 rounded-lg border bg-card text-xs space-y-1">
                      {imageResult.success ? (
                        <>
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-muted-foreground">{t("lesionClassification")}:</span>
                            <span
                              className={`px-2 py-0.5 rounded font-semibold ${
                                (imageResult.is_suspicious_lesion ?? imageResult.is_melioidosis)
                                  ? "bg-red-50 text-red-700 border border-red-200"
                                  : "bg-emerald-50 text-emerald-700 border border-emerald-200"
                              }`}
                            >
                              {imageResult.prediction}
                            </span>
                          </div>
                          <div className="flex items-center justify-between text-muted-foreground">
                            <span>{t("modelConfidence")}:</span>
                            <span className="font-semibold text-foreground">
                              {imageResult.confidence}%
                            </span>
                          </div>
                        </>
                      ) : (
                        <div className="text-amber-700">
                          {imageResult.message || t("modelNotTrainedNotice")}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}

          <p className="mt-2.5 text-xs text-muted-foreground">{t("uploadDesc")}</p>
        </Section>

        {error && (
          <div className="rounded-lg border border-destructive/30 bg-destructive/5 px-4 py-3 text-sm text-destructive flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        <button
          type="submit"
          disabled={submitting}
          className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-primary px-6 py-3.5 text-sm sm:text-base font-semibold text-primary-foreground shadow-sm hover:opacity-95 transition disabled:opacity-60 disabled:cursor-not-allowed"
        >
          {submitting ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              Analyzing...
            </>
          ) : (
            <>
              <Stethoscope className="h-4 w-4" />
              {t("predictRisk")}
            </>
          )}
        </button>
      </form>
    </div>
  );
}

function Section({
  step,
  title,
  children,
}: {
  step: string;
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section
      className="rounded-xl border border-border bg-card p-5 sm:p-6"
      style={{ boxShadow: "var(--shadow-medical)" }}
    >
      <div className="flex items-center gap-2.5 mb-4">
        <span className="text-xs font-semibold text-primary bg-accent px-2 py-0.5 rounded">
          {step}
        </span>
        <h2 className="text-base font-semibold text-foreground">{title}</h2>
      </div>
      {children}
    </section>
  );
}

function CheckGrid({
  items,
  state,
  onToggle,
}: {
  items: readonly (readonly [string, string])[];
  state: Record<string, boolean>;
  onToggle: (k: string) => void;
}) {
  const { t } = useTranslation();

  return (
    <div className="grid sm:grid-cols-2 md:grid-cols-3 gap-2">
      {items.map(([key, label]) => {
        const active = !!state[key];

        return (
          <button
            key={key}
            type="button"
            onClick={() => onToggle(key)}
            className={`flex items-center gap-2.5 rounded-lg border px-3 py-2 text-sm text-left transition-colors ${
              active
                ? "border-primary bg-accent/70 text-accent-foreground font-medium"
                : "border-input bg-background text-foreground hover:bg-muted/50"
            }`}
          >
            <span
              className={`h-4 w-4 rounded border grid place-items-center shrink-0 transition-colors ${
                active ? "border-primary bg-primary text-primary-foreground" : "border-input"
              }`}
            >
              {active && (
                <svg viewBox="0 0 20 20" fill="currentColor" className="h-3 w-3">
                  <path
                    fillRule="evenodd"
                    d="M16.7 5.3a1 1 0 010 1.4l-7 7a1 1 0 01-1.4 0l-3-3a1 1 0 111.4-1.4L9 11.6l6.3-6.3a1 1 0 011.4 0z"
                    clipRule="evenodd"
                  />
                </svg>
              )}
            </span>

            <span className="leading-snug">{t(label)}</span>
          </button>
        );
      })}
    </div>
  );
}
