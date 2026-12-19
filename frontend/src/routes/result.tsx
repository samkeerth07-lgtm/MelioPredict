import "../i18n";
import { createFileRoute, Link } from "@tanstack/react-router";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  AlertTriangle,
  CheckCircle2,
  RotateCcw,
  Sparkles,
  AlertCircle,
  ChevronDown,
  Stethoscope,
} from "lucide-react";
import { AppHeader } from "@/components/AppHeader";
import {
  computeMultimodalScore,
  type ClinicalPredictionResponse,
  type ImagePredictionResult,
  type MultimodalAssessment,
} from "@/lib/prediction";

type ClinicalAssessmentInput = {
  fever?: number;
  weakness?: number;
  skin_redness?: number;
  skin_swelling?: number;
  skin_ulcer?: number;
  joint_pain?: number;
  difficulty_moving?: number;
  persistent_cough?: number;
  diabetes?: number;
  kidney_disease?: number;
  lung_disease?: number;
  immune_disorder?: number;
  imageName?: string;
  [key: string]: unknown;
};

export const Route = createFileRoute("/result")({
  component: ResultPage,
});

function ResultPage() {
  const [result, setResult] = useState<ClinicalPredictionResponse | null>(null);
  const [input, setInput] = useState<ClinicalAssessmentInput | null>(null);
  const [imageResult, setImageResult] = useState<ImagePredictionResult | null>(null);
  const [imageError, setImageError] = useState<string | null>(null);
  const [storedMultimodal, setStoredMultimodal] = useState<MultimodalAssessment | null>(null);
  const [imageData, setImageData] = useState<string | null>(null);

  const { t } = useTranslation();

  useEffect(() => {
    const raw = sessionStorage.getItem("melio_result");
    if (raw) {
      try {
        setResult(JSON.parse(raw) as ClinicalPredictionResponse);
      } catch (e) {
        console.error(e);
      }
    }

    const patient = sessionStorage.getItem("melio_input");
    if (patient) {
      try {
        setInput(JSON.parse(patient) as ClinicalAssessmentInput);
      } catch (e) {
        console.error(e);
      }
    }

    const rawImageResult = sessionStorage.getItem("melio_image_result");
    if (rawImageResult) {
      try {
        setImageResult(JSON.parse(rawImageResult) as ImagePredictionResult);
      } catch (e) {
        console.error(e);
      }
    }

    const rawImageError = sessionStorage.getItem("melio_image_error");
    if (rawImageError) {
      setImageError(rawImageError);
    }

    const rawMultimodal = sessionStorage.getItem("melio_multimodal");
    if (rawMultimodal) {
      try {
        setStoredMultimodal(JSON.parse(rawMultimodal) as MultimodalAssessment);
      } catch (e) {
        console.error(e);
      }
    }

    const rawImageData = sessionStorage.getItem("melio_image_data");
    if (rawImageData) {
      setImageData(rawImageData);
    }
  }, []);

  if (!result) {
    return (
      <div className="min-h-screen bg-background flex flex-col">
        <AppHeader backTo="/predict" backLabel={t("newAssessment")} />
        <div className="flex-1 flex flex-col items-center justify-center px-4 text-center">
          <h2 className="text-lg font-semibold text-foreground">{t("noPredictionFound")}</h2>
          <Link
            to="/predict"
            className="mt-4 inline-flex items-center gap-2 rounded-lg bg-primary px-4 py-2 text-sm font-medium text-primary-foreground"
          >
            {t("newAssessment")}
          </Link>
        </div>
      </div>
    );
  }

  const multimodal =
    storedMultimodal ?? computeMultimodalScore(result, imageResult, Boolean(input?.skin_ulcer));
  const isHigh = multimodal.final_prediction === "High Risk";
  const isSuspiciousLesion = Boolean(
    imageResult?.is_suspicious_lesion ?? imageResult?.is_melioidosis,
  );
  const symptomCount = [
    input?.fever,
    input?.weakness,
    input?.skin_redness,
    input?.skin_swelling,
    input?.skin_ulcer,
    input?.joint_pain,
    input?.difficulty_moving,
    input?.persistent_cough,
  ].filter(Boolean).length;

  const severityLabelMap = {
    Mild: "severityMild",
    Moderate: "severityModerate",
    Severe: "severitySevere",
  } as const;

  const stageLabelMap = {
    "General Observation": "stageGeneralObservation",
    "Localized Skin Infection": "stageLocalizedSkinInfection",
    "Possible Pulmonary Infection": "stagePossiblePulmonaryInfection",
    "Possible Systemic Infection": "stagePossibleSystemicInfection",
  } as const;

  let severity: keyof typeof severityLabelMap = "Mild";
  if (
    isHigh &&
    (input?.skin_ulcer || input?.persistent_cough || input?.diabetes || input?.immune_disorder)
  ) {
    severity = "Severe";
  } else if (isHigh || symptomCount >= 3) {
    severity = "Moderate";
  }

  let stage: keyof typeof stageLabelMap = "General Observation";
  if (input?.skin_redness && input?.skin_swelling && input?.skin_ulcer) {
    stage = "Localized Skin Infection";
  }
  if (input?.persistent_cough && input?.fever) {
    stage = "Possible Pulmonary Infection";
  }
  if (input?.joint_pain && input?.weakness && input?.fever) {
    stage = "Possible Systemic Infection";
  }

  let antibiotics: Array<
    | "noAntibioticsRecommended"
    | "consultPhysicianIfSymptomsPersist"
    | "ceftazidime"
    | "meropenem"
    | "imipenem"
    | "trimethoprimSulfamethoxazole"
  > = [];

  if (severity === "Mild") {
    antibiotics = ["noAntibioticsRecommended", "consultPhysicianIfSymptomsPersist"];
  } else if (severity === "Moderate") {
    antibiotics = ["ceftazidime", "meropenem"];
  } else {
    antibiotics = ["meropenem", "imipenem", "ceftazidime", "trimethoprimSulfamethoxazole"];
  }

  const tests: Array<
    "completeBloodCount" | "bloodCulture" | "chestXRay" | "woundCulture" | "bloodSugarTest"
  > = ["completeBloodCount"];

  if (isHigh) tests.push("bloodCulture");
  if (input?.persistent_cough) tests.push("chestXRay");
  if (input?.skin_ulcer || isSuspiciousLesion) tests.push("woundCulture");
  if (input?.diabetes) tests.push("bloodSugarTest");

  const severityLabel = severityLabelMap[severity];
  const stageLabel = stageLabelMap[stage] || "stageGeneralObservation";

  return (
    <div className="min-h-screen bg-background">
      <AppHeader backTo="/predict" backLabel={t("newAssessment")} />

      <main className="max-w-4xl mx-auto px-4 sm:px-6 py-8 sm:py-10 space-y-6">
        <div className="flex items-center justify-between gap-4">
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-foreground">
            {t("predictionResult")}
          </h1>
          <Link
            to="/predict"
            className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-card px-3.5 py-2 text-xs sm:text-sm font-medium text-foreground hover:bg-muted/60 transition"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            {t("runAnotherAssessment")}
          </Link>
        </div>

        {/* Executive Multimodal Risk Summary */}
        <section
          className="rounded-xl border border-border bg-card p-6 sm:p-7"
          style={{ boxShadow: "var(--shadow-medical)" }}
        >
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <p className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
                {t("diseasePrediction")}
              </p>
              <div className="mt-1.5 flex items-center gap-3">
                <span
                  className={`text-2xl sm:text-3xl font-bold ${
                    isHigh ? "text-red-600" : "text-emerald-600"
                  }`}
                >
                  {isHigh ? t("highRisk") : t("lowRisk")}
                </span>
                <span className="text-sm font-semibold text-muted-foreground">
                  ({multimodal.final_score}%)
                </span>
              </div>
              <p className="text-xs text-muted-foreground mt-1">
                {multimodal.fusion_mode === "multimodal_weighted"
                  ? t("multimodalMode")
                  : t("clinicalOnlyMode")}
              </p>
            </div>

            <span
              className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full text-xs font-semibold border ${
                isHigh
                  ? "bg-red-50 text-red-700 border-red-200"
                  : "bg-emerald-50 text-emerald-700 border-emerald-200"
              }`}
            >
              {isHigh ? (
                <AlertTriangle className="h-3.5 w-3.5" />
              ) : (
                <CheckCircle2 className="h-3.5 w-3.5" />
              )}
              {isHigh ? t("highRisk") : t("lowRisk")}
            </span>
          </div>

          <div className="mt-5">
            <div className="flex items-center justify-between text-xs font-medium text-muted-foreground mb-2">
              <span>{t("combinedRiskScore")}</span>
              <span className="text-foreground font-semibold">{multimodal.final_score}%</span>
            </div>
            <div className="h-2.5 bg-muted rounded-full overflow-hidden">
              <div
                className={`h-full rounded-full transition-all ${
                  isHigh ? "bg-red-500" : "bg-emerald-500"
                }`}
                style={{ width: `${multimodal.final_score}%` }}
              />
            </div>
          </div>

          <div className="mt-5 grid sm:grid-cols-2 gap-3">
            <div className="rounded-lg border border-border bg-muted/30 px-4 py-3 flex items-center justify-between">
              <div>
                <p className="text-xs text-muted-foreground">{t("clinicalRiskScore")}</p>
                <p className="text-xs text-muted-foreground/80 mt-0.5">
                  Weight: {Math.round(multimodal.weights.clinical * 100)}%
                </p>
              </div>
              <span className="text-lg font-bold text-foreground">
                {multimodal.clinical_risk_score}%
              </span>
            </div>

            <div className="rounded-lg border border-border bg-muted/30 px-4 py-3 flex items-center justify-between">
              <div>
                <p className="text-xs text-muted-foreground">{t("visualLesionScore")}</p>
                <p className="text-xs text-muted-foreground/80 mt-0.5">
                  Weight: {Math.round(multimodal.weights.vision * 100)}%
                </p>
              </div>
              <span className="text-lg font-bold text-foreground">
                {multimodal.lesion_risk_score !== null ? `${multimodal.lesion_risk_score}%` : "N/A"}
              </span>
            </div>
          </div>

          {multimodal.clinical_gated && (
            <div className="mt-4 rounded-lg border border-blue-200 bg-blue-50/70 px-3.5 py-2.5 text-xs text-blue-900">
              {t("clinicalGatedNote")}
            </div>
          )}
        </section>

        {/* Middle 2-Column Section: Vision + Clinical Guidance */}
        <div className="grid md:grid-cols-2 gap-6">
          {/* Skin Lesion Analysis */}
          <section
            className="rounded-xl border border-border bg-card p-6 flex flex-col justify-between"
            style={{ boxShadow: "var(--shadow-medical)" }}
          >
            <div>
              <div className="flex items-center gap-2 mb-1">
                <Sparkles className="h-4 w-4 text-primary" />
                <h2 className="text-base font-semibold text-foreground">{t("imageAnalysis")}</h2>
              </div>
              <p className="text-xs text-muted-foreground mb-4">{t("imageAnalysisDesc")}</p>

              {imageData ? (
                <div className="space-y-4">
                  <div className="flex items-center gap-4">
                    <img
                      src={imageData}
                      alt={t("imagePreview")}
                      className="w-24 h-24 object-cover rounded-lg border shrink-0"
                    />
                    <div className="min-w-0 flex-1">
                      {imageResult?.success ? (
                        <>
                          <p className="text-xs text-muted-foreground">{t("lesionClassification")}</p>
                          <p
                            className={`text-base font-bold mt-0.5 ${
                              isSuspiciousLesion ? "text-red-600" : "text-emerald-600"
                            }`}
                          >
                            {imageResult.prediction}
                          </p>
                          <p className="text-xs text-muted-foreground mt-1">
                            {t("modelConfidence")}:{" "}
                            <span className="font-semibold text-foreground">
                              {imageResult.confidence}%
                            </span>
                          </p>
                        </>
                      ) : (
                        <div className="rounded-lg border border-amber-200 bg-amber-50/70 p-2.5 text-xs text-amber-900 flex items-start gap-2">
                          <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
                          <span>{imageError || imageResult?.message || t("modelNotTrainedNotice")}</span>
                        </div>
                      )}
                    </div>
                  </div>

                  {imageResult?.success && imageResult.probabilities && (
                    <div className="rounded-lg border border-border bg-muted/30 p-3 text-xs space-y-1.5">
                      {Object.entries(imageResult.probabilities).map(([cls, prob]) => (
                        <div key={cls} className="flex justify-between text-muted-foreground">
                          <span className="capitalize">{cls.replace(/_/g, " ")}</span>
                          <span className="font-mono font-medium text-foreground">
                            {typeof prob === "number" ? `${prob}%` : String(prob)}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ) : (
                <div className="rounded-lg border border-dashed border-border py-8 px-4 text-center text-xs text-muted-foreground">
                  No skin lesion image was attached for this assessment.
                </div>
              )}
            </div>

            <p className="mt-4 pt-3 border-t border-border text-[11px] text-muted-foreground leading-relaxed">
              {t("experimentalDisclaimer")}
            </p>
          </section>

          {/* Clinical Guidance & Recommendation */}
          <section
            className="rounded-xl border border-border bg-card p-6 space-y-4"
            style={{ boxShadow: "var(--shadow-medical)" }}
          >
            <div className="flex items-center gap-2">
              <Stethoscope className="h-4 w-4 text-primary" />
              <h2 className="text-base font-semibold text-foreground">{t("clinicalGuidance")}</h2>
            </div>

            <div className="grid grid-cols-2 gap-2.5 text-xs">
              <div className="rounded-lg border border-border bg-muted/30 p-3">
                <p className="text-muted-foreground">{t("severityLevel")}</p>
                <p className="font-semibold text-foreground mt-0.5">{t(severityLabel)}</p>
              </div>
              <div className="rounded-lg border border-border bg-muted/30 p-3">
                <p className="text-muted-foreground">{t("possibleClinicalPresentation")}</p>
                <p className="font-semibold text-foreground mt-0.5">{t(stageLabel)}</p>
              </div>
            </div>

            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground mb-2">
                {t("suggestedDiagnosticTests")}
              </h3>
              <ul className="list-disc ml-4 text-xs sm:text-sm text-foreground space-y-1">
                {tests.map((test) => (
                  <li key={test}>{t(test)}</li>
                ))}
              </ul>
            </div>

            <div className="pt-2 border-t border-border">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground mb-2">
                {t("recommendation")}
              </h3>
              {isHigh ? (
                <ul className="list-disc ml-4 text-xs sm:text-sm text-red-700 space-y-1">
                  <li>{t("consultDoctor")}</li>
                  <li>{t("performBloodCulture")}</li>
                  <li>{t("seekAntibioticEvaluation")}</li>
                  <li>{t("avoidDelayInTreatment")}</li>
                </ul>
              ) : (
                <ul className="list-disc ml-4 text-xs sm:text-sm text-emerald-700 space-y-1">
                  <li>{t("maintainGoodHygiene")}</li>
                  <li>{t("avoidExposure")}</li>
                  <li>{t("monitorSymptoms")}</li>
                  <li>{t("consultIfWorsen")}</li>
                </ul>
              )}
            </div>
          </section>
        </div>

        {/* Educational Note */}
        <section
          className="rounded-xl border border-border bg-card p-5 sm:p-6"
          style={{ boxShadow: "var(--shadow-medical)" }}
        >
          <h3 className="text-sm font-semibold text-foreground">{t("commonAntibioticsUsed")}</h3>
          <div className="mt-2 flex flex-wrap gap-2">
            {antibiotics.map((drug) => (
              <span
                key={drug}
                className="inline-flex items-center rounded-md border border-border bg-muted/40 px-2.5 py-1 text-xs font-medium text-foreground"
              >
                {t(drug)}
              </span>
            ))}
          </div>
          <div className="mt-4 rounded-lg border border-amber-200 bg-amber-50/70 p-3 text-xs text-amber-950 leading-relaxed">
            <strong>{t("educationalNote")}:</strong> {t("educationalNoteBody")}
          </div>
        </section>

        {/* Collapsible Technical Details */}
        <details className="rounded-xl border border-border bg-card px-5 py-3.5">
          <summary className="cursor-pointer list-none flex items-center justify-between text-xs font-semibold text-muted-foreground hover:text-foreground">
            <span>{t("apiResponse")} (Technical Details)</span>
            <ChevronDown className="h-4 w-4" />
          </summary>
          <div className="mt-4 grid md:grid-cols-2 gap-4">
            <div>
              <p className="text-xs font-medium text-muted-foreground mb-1">
                Clinical Tabular API Response:
              </p>
              <pre className="bg-muted/50 rounded-lg p-3 text-xs overflow-auto font-mono">
                {JSON.stringify(result, null, 2)}
              </pre>
            </div>
            <div>
              <p className="text-xs font-medium text-muted-foreground mb-1">
                Multimodal Fusion Assessment:
              </p>
              <pre className="bg-muted/50 rounded-lg p-3 text-xs overflow-auto font-mono">
                {JSON.stringify(multimodal, null, 2)}
              </pre>
            </div>
            {imageResult && (
              <div className="md:col-span-2">
                <p className="text-xs font-medium text-muted-foreground mb-1">
                  Deep Learning Vision API Response:
                </p>
                <pre className="bg-muted/50 rounded-lg p-3 text-xs overflow-auto font-mono">
                  {JSON.stringify(imageResult, null, 2)}
                </pre>
              </div>
            )}
          </div>
        </details>
      </main>
    </div>
  );
}
