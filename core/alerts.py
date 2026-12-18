"""GenAI ranger dispatch alert generator with calibrated uncertainty and multilingual fallback."""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv

SUPPORTED_LANGUAGES = ("English", "Hindi", "Marathi")
GEMINI_MODELS = ("gemini-2.5-flash", "gemini-2.5-flash-lite")


def _parse_confidence(conf_raw: Any) -> float:
    if isinstance(conf_raw, str):
        cleaned = conf_raw.strip().rstrip("%")
        try:
            val = float(cleaned)
            return val / 100.0 if val > 1.0 else val
        except ValueError:
            return 0.0
    try:
        val = float(conf_raw)
        return val / 100.0 if val > 1.0 else val
    except (TypeError, ValueError):
        return 0.0


def classify_uncertainty(confidence: float | str) -> dict[str, str]:
    """Classify detection confidence into a calibrated uncertainty tier."""
    conf = _parse_confidence(confidence)
    if conf >= 0.85:
        return {
            "tier": "Low Uncertainty",
            "badge_tone": "emerald",
            "guidance_en": "High-confidence threat signature; recommend immediate patrol dispatch.",
            "guidance_hi": "उच्च-विश्वास खतरा संकेत; तत्काल गश्ती दल (पेट्रोल यूनिट) भेजने की अनुशंसा की जाती है।",
            "guidance_mr": "उच्च-विश्वासार्ह धोका संकेत; तात्काळ गस्त पथक (पॅट्रोल युनिट) पाठवण्याची शिफारस आहे.",
        }
    if conf >= 0.70:
        return {
            "tier": "Moderate Uncertainty",
            "badge_tone": "amber",
            "guidance_en": (
                "Moderate uncertainty; advise ranger to verify the audio clip for possible "
                "motorbike or generator overlap before dispatching a full unit."
            ),
            "guidance_hi": (
                "मध्यम अनिश्चितता; पूर्ण दल भेजने से पहले मोटरबाइक या जनरेटर के शोर के "
                "संभावित ओवरलैप की जांच हेतु रेंजर द्वारा ऑडियो क्लिप की पुष्टि आवश्यक है।"
            ),
            "guidance_mr": (
                "मध्यम अनिश्चितता; पूर्ण पथक पाठवण्यापूर्वी मोटारबाईक किंवा जनरेटरच्या "
                "आवाजाचा संभाव्य गोंधळ तपासण्यासाठी रेंजरने ऑडिओ क्लिप तपासून खात्री करावी."
            ),
        }
    return {
        "tier": "Suppressed",
        "badge_tone": "blue",
        "guidance_en": "Below dispatch threshold (<70%); ambient monitoring only—no unit dispatch.",
        "guidance_hi": "चेतावनी सीमा (<70%) से नीचे; केवल परिवेश निगरानी—कोई गश्ती डिस्पैच आवश्यक नहीं।",
        "guidance_mr": "इशारा मर्यादेपेक्षा (<70%) कमी; केवळ सभोवतालचे निरीक्षण—कोणत्याही पथकाची आवश्यकता नाही.",
    }


def _extract_alert_context(
    incident_data: dict[str, Any],
    route_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    sensor_label = str(incident_data.get("sensor", "Sensor 1"))
    sector_label = str(incident_data.get("sector", "Sahyadri Reserve"))
    coords = str(incident_data.get("coords", "(0, 0)"))
    detected_sound = str(
        incident_data.get("predicted_class") or incident_data.get("label") or "chainsaw"
    )
    conf_raw = incident_data.get("confidence", 0.94)
    conf_float = _parse_confidence(conf_raw)
    confidence_pct = f"{conf_float * 100:.0f}%"
    uncertainty = classify_uncertainty(conf_float)

    route = route_summary or {}
    eta_minutes = route.get("eta_minutes", 45.0)
    total_cost = route.get("total_cost", 30)
    start_point = route.get("start_point", "RFO Base (Sahyadri)")
    terrain_warning = route.get(
        "terrain_warning",
        "Route avoids deep river crossings where possible; expect steep hill ridges and dense canopy.",
    )
    return {
        "sensor": sensor_label,
        "sector": sector_label,
        "coords": coords,
        "sound": detected_sound,
        "confidence_pct": confidence_pct,
        "uncertainty_tier": uncertainty["tier"],
        "uncertainty_badge_tone": uncertainty["badge_tone"],
        "guidance_en": uncertainty["guidance_en"],
        "guidance_hi": uncertainty["guidance_hi"],
        "guidance_mr": uncertainty["guidance_mr"],
        "eta_minutes": eta_minutes,
        "total_cost": total_cost,
        "start_point": start_point,
        "terrain_warning": terrain_warning,
    }


def _offline_template(ctx: dict[str, Any], language: str) -> dict[str, Any]:
    if language == "Hindi":
        tier_hi = {
            "Low Uncertainty": "कम अनिश्चितता (Low Uncertainty)",
            "Moderate Uncertainty": "मध्यम अनिश्चितता (Moderate Uncertainty)",
            "Suppressed": "दबाया गया / निगरानी (Suppressed)",
        }.get(ctx["uncertainty_tier"], ctx["uncertainty_tier"])
        title = f"🚨 रेंजर डिस्पैच अलर्ट — {ctx['sensor']} ({ctx['sector']})"
        body = (
            f"**सेंसर एवं स्थान:** {ctx['sensor']} — {ctx['sector']} {ctx['coords']}\n\n"
            f"**पहचानी गई ध्वनि:** `{ctx['sound']}` (विश्वास स्तर: **{ctx['confidence_pct']}**)\n\n"
            f"**मॉडल अनिश्चितता स्तर:** **{tier_hi}** — {ctx['guidance_hi']}\n\n"
            f"**अनुशंसित मार्ग ({ctx['start_point']} से):** अनुमानित पहुँच समय **{ctx['eta_minutes']} मिनट** "
            f"(भू-भाग लागत: {ctx['total_cost']})। **चेतावनी:** {ctx['terrain_warning']}\n\n"
            f"**मानवीय सत्यापन आवश्यक:** किसी भी प्रवर्तन कार्रवाई से पहले ड्यूटी रेंजर द्वारा ऑडियो क्लिप और स्थान की पुष्टि अनिवार्य है।"
        )
    elif language == "Marathi":
        tier_mr = {
            "Low Uncertainty": "कमी अनिश्चितता (Low Uncertainty)",
            "Moderate Uncertainty": "मध्यम अनिश्चितता (Moderate Uncertainty)",
            "Suppressed": "निरीक्षणाधीन (Suppressed)",
        }.get(ctx["uncertainty_tier"], ctx["uncertainty_tier"])
        title = f"🚨 रेंजर डिस्पॅच अलर्ट — {ctx['sensor']} ({ctx['sector']})"
        body = (
            f"**सेन्सर व ठिकाण:** {ctx['sensor']} — {ctx['sector']} {ctx['coords']}\n\n"
            f"**आढळलेला आवाज:** `{ctx['sound']}` (विश्वासार्हता: **{ctx['confidence_pct']}**)\n\n"
            f"**मॉडेल अनिश्चितता पातळी:** **{tier_mr}** — {ctx['guidance_mr']}\n\n"
            f"**शिफारस केलेला मार्ग ({ctx['start_point']} पासून):** अंदाजे पोहोचण्याचा वेळ **{ctx['eta_minutes']} मिनिटे** "
            f"(भूप्रदेश खर्च: {ctx['total_cost']}). **भू-भाग इशारा:** {ctx['terrain_warning']}\n\n"
            f"**मानवी पडताळणी आवश्यक:** कोणतीही प्रत्यक्ष कारवाई करण्यापूर्वी रेंजरने ऑडिओ व घटनेची खात्री करणे बंधनकारक आहे."
        )
    else:
        title = f"🚨 Ranger Dispatch Alert — {ctx['sensor']} ({ctx['sector']})"
        body = (
            f"**Sensor & Sector:** {ctx['sensor']} — {ctx['sector']} {ctx['coords']}\n\n"
            f"**Detected Sound:** `{ctx['sound']}` (**{ctx['confidence_pct']}** confidence)\n\n"
            f"**Model Uncertainty Tier:** **{ctx['uncertainty_tier']}** — {ctx['guidance_en']}\n\n"
            f"**Recommended Route (from {ctx['start_point']}):** Estimated arrival in **{ctx['eta_minutes']} min** "
            f"(terrain cost {ctx['total_cost']}). **Terrain Warning:** {ctx['terrain_warning']}\n\n"
            f"**Human Verification Required:** On-duty ranger confirmation is mandatory before initiating field enforcement."
        )

    return {
        "status": "ok",
        "title": title,
        "body": body,
        "summary": body,
        "language": language,
        "source": "Offline Template Fallback",
        "uncertainty_tier": ctx["uncertainty_tier"],
        "uncertainty_badge_tone": ctx["uncertainty_badge_tone"],
        "uncertainty_guidance": ctx["guidance_en"],
    }


def generate_incident_alert(
    incident_data: dict[str, Any] | None = None,
    route_summary: dict[str, Any] | None = None,
    language: str = "English",
    *,
    sensor: dict[str, Any] | None = None,
    detection_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a concise ranger dispatch alert via Gemini AI or offline templates."""
    load_dotenv(override=True)
    lang = language if language in SUPPORTED_LANGUAGES else "English"

    merged_incident: dict[str, Any] = dict(incident_data or {})
    if sensor and "sensor" not in merged_incident:
        merged_incident["sensor"] = sensor.get("name", "Sensor 1")
        merged_incident["sector"] = sensor.get("sector", "Sahyadri Reserve")
        merged_incident["coords"] = f"({sensor.get('row', 0)}, {sensor.get('col', 0)})"
    if detection_result:
        merged_incident.setdefault("predicted_class", detection_result.get("label", "chainsaw"))
        merged_incident.setdefault("confidence", detection_result.get("confidence", 0.94))

    ctx = _extract_alert_context(merged_incident, route_summary)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    error_detail: str | None = None

    if api_key:
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            prompt = (
                f"You are ForestEar's field dispatch assistant for Maharashtra's Western Ghats (Sahyadri) reserve, "
                f"supporting Beat Forest Officers and Range Forest Officer (RFO) patrols. Write a concise, plain-language "
                f"field alert in {lang} (use natural Devanagari script if Hindi or Marathi). "
                f"Include every detail below in 5 short bullet points or lines:\n"
                f"- Sensor & Sector: {ctx['sensor']} ({ctx['sector']}) at {ctx['coords']}\n"
                f"- Detected Sound & Confidence: {ctx['sound']} ({ctx['confidence_pct']})\n"
                f"- Calibrated Uncertainty Tier: {ctx['uncertainty_tier']} — {ctx['guidance_en']}\n"
                f"- Recommended Route from {ctx['start_point']}: ETA {ctx['eta_minutes']} min, "
                f"terrain cost {ctx['total_cost']}, warning: {ctx['terrain_warning']}\n"
                f"- Explicit reminder: Human ranger verification is required before action."
            )
            last_exc: Exception | None = None
            for idx, model_name in enumerate(GEMINI_MODELS):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                    )
                    text = (getattr(response, "text", None) or "").strip()
                    if text:
                        fallback = _offline_template(ctx, lang)
                        return {
                            "status": "ok",
                            "title": fallback["title"],
                            "body": text,
                            "summary": text,
                            "language": lang,
                            "source": "Gemini AI",
                            "model": model_name,
                            "uncertainty_tier": ctx["uncertainty_tier"],
                            "uncertainty_badge_tone": ctx["uncertainty_badge_tone"],
                            "uncertainty_guidance": ctx["guidance_en"],
                            "error_detail": None,
                        }
                except Exception as model_exc:
                    last_exc = model_exc
                    err_text = str(model_exc)
                    err_code = getattr(model_exc, "code", None)
                    print(
                        f"[ForestEar Gemini Alert Error] model={model_name} "
                        f"{type(model_exc).__name__}: {model_exc}",
                        flush=True,
                    )
                    is_retryable_model_err = (
                        err_code in (429, 404)
                        or "429" in err_text
                        or "404" in err_text
                        or "RESOURCE_EXHAUSTED" in err_text.upper()
                        or "NOT_FOUND" in err_text.upper()
                    )
                    if idx < len(GEMINI_MODELS) - 1 and is_retryable_model_err:
                        continue
                    break
            if last_exc is not None:
                error_detail = f"{type(last_exc).__name__}: {str(last_exc).splitlines()[0][:140]}"
        except Exception as exc:
            print(
                f"[ForestEar Gemini Alert Error] {type(exc).__name__}: {exc}",
                flush=True,
            )
            error_detail = f"{type(exc).__name__}: {str(exc).splitlines()[0][:140]}"
    else:
        error_detail = "GEMINI_API_KEY not found in .env"

    result = _offline_template(ctx, lang)
    result["error_detail"] = error_detail
    return result
