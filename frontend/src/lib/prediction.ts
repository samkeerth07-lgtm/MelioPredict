export type PredictionInput = {
  age: number;
  gender: "male" | "female";
  symptoms: Record<string, boolean>;
  history: Record<string, boolean>;
  exposure: Record<string, boolean>;
};

export type ClinicalPredictionResponse = {
  prediction: string;
  probability: number;
  risk_probability?: number;
};

export type ImagePredictionResult = {
  success?: boolean;
  error?: string;
  prediction?: string;
  raw_class?: string;
  confidence?: number;
  lesion_probability?: number;
  is_suspicious_lesion?: boolean;
  is_melioidosis?: boolean;
  message?: string;
  disclaimer?: string;
  probabilities?: Record<string, number>;
};

export type MultimodalAssessment = {
  final_score: number;
  final_prediction: "High Risk" | "Low Risk";
  clinical_risk_score: number;
  lesion_risk_score: number | null;
  weights: { clinical: number; vision: number };
  fusion_mode: "multimodal_weighted" | "clinical_only";
  clinical_gated: boolean;
};

export const CLINICAL_WEIGHT = 0.65;
export const VISION_WEIGHT = 0.35;

/**
 * Computes the true probability of High Risk [0, 100] from a tabular API response.
 * Supports both `risk_probability` (v2.1+) and legacy `probability` + `prediction`.
 */
export function extractClinicalRiskPct(res: ClinicalPredictionResponse): number {
  if (typeof res.risk_probability === "number") {
    return res.risk_probability;
  }
  return res.prediction === "High Risk"
    ? res.probability
    : Math.max(0, Math.min(100, 100 - res.probability));
}

/**
 * Client-side mirror of backend/app.py `compute_multimodal_score` used as a
 * seamless fallback when speaking to an endpoint that does not return `multimodal`.
 */
export function computeMultimodalScore(
  clinicalRes: ClinicalPredictionResponse,
  imageRes: ImagePredictionResult | null,
  hasSkinUlcer = false,
): MultimodalAssessment {
  const clinicalRisk = extractClinicalRiskPct(clinicalRes);

  if (imageRes && imageRes.success) {
    let lesionProb: number;
    if (typeof imageRes.lesion_probability === "number") {
      lesionProb = imageRes.lesion_probability;
    } else if (imageRes.is_suspicious_lesion || imageRes.is_melioidosis) {
      lesionProb = Number(imageRes.confidence ?? 0);
    } else {
      lesionProb = Math.max(0, 100 - Number(imageRes.confidence ?? 100));
    }

    const rawScore = CLINICAL_WEIGHT * clinicalRisk + VISION_WEIGHT * lesionProb;
    let finalScore = rawScore;
    let gated = false;

    if (clinicalRisk < 20 && !hasSkinUlcer && rawScore > 45) {
      finalScore = 45;
      gated = true;
    }

    const rounded = Math.round(finalScore * 100) / 100;
    return {
      final_score: rounded,
      final_prediction: rounded >= 50 ? "High Risk" : "Low Risk",
      clinical_risk_score: Math.round(clinicalRisk * 100) / 100,
      lesion_risk_score: Math.round(lesionProb * 100) / 100,
      weights: { clinical: CLINICAL_WEIGHT, vision: VISION_WEIGHT },
      fusion_mode: "multimodal_weighted",
      clinical_gated: gated,
    };
  }

  const rounded = Math.round(clinicalRisk * 100) / 100;
  return {
    final_score: rounded,
    final_prediction: rounded >= 50 ? "High Risk" : "Low Risk",
    clinical_risk_score: rounded,
    lesion_risk_score: null,
    weights: { clinical: 1, vision: 0 },
    fusion_mode: "clinical_only",
    clinical_gated: false,
  };
}
