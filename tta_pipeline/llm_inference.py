"""Tools for invoking an LLM to derive anatomy-driven ROI plans."""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from openai import OpenAI  # type: ignore

from .config import LLMConfig

LOGGER = logging.getLogger(__name__)


def _extract_json_from_llm_response(content: str) -> Dict:
    """Extract JSON from LLM response, handling markdown code blocks and other formats.

    Supports multiple formats:
    - Plain JSON: {"key": "value"}
    - Markdown code blocks: ```json\n{...}\n```
    - Code blocks without language: ```\n{...}\n```
    - JSON with surrounding text

    Parameters
    ----------
    content : str
        The raw LLM response content.

    Returns
    -------
    Dict
        Parsed JSON dictionary.

    Raises
    ------
    json.JSONDecodeError
        If no valid JSON can be extracted.
    """
    if not content or not isinstance(content, str):
        raise json.JSONDecodeError(
            "Empty or invalid content", content or "", 0)

    content = content.strip()

    # Strategy 1: Try direct JSON parsing (fastest path)
    if content.startswith('{') or content.startswith('['):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass  # Fall through to other strategies

    # Strategy 2: Extract from markdown code blocks (```json ... ``` or ``` ... ```)
    # Match ```json\n...\n``` or ```\n...\n```
    code_block_patterns = [
        r'```json\s*\n(.*?)\n```',  # ```json\n...\n```
        r'```\s*\n(.*?)\n```',       # ```\n...\n```
        r'```json\s*(.*?)```',       # ```json...``` (no newlines)
        r'```(.*?)```',              # ```...``` (no newlines)
    ]

    for pattern in code_block_patterns:
        match = re.search(pattern, content, re.DOTALL)
        if match:
            json_str = match.group(1).strip()
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                continue  # Try next pattern

    # Strategy 3: Find JSON object between { and } (greedy match)
    json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
    matches = re.findall(json_pattern, content, re.DOTALL)

    for json_candidate in matches:
        try:
            return json.loads(json_candidate)
        except json.JSONDecodeError:
            continue

    # Strategy 4: Try to find and extract the largest {...} block
    brace_start = content.find('{')
    if brace_start != -1:
        # Find matching closing brace
        brace_count = 0
        for i in range(brace_start, len(content)):
            if content[i] == '{':
                brace_count += 1
            elif content[i] == '}':
                brace_count -= 1
                if brace_count == 0:
                    json_str = content[brace_start:i+1]
                    try:
                        return json.loads(json_str)
                    except json.JSONDecodeError:
                        break

    # If all strategies fail, raise an error with helpful message
    raise json.JSONDecodeError(
        f"Could not extract valid JSON from LLM response. Content preview: {content[:200]}...",
        content,
        0
    )


@dataclass
class AnatomyPlan:
    """Container storing the LLM reasoning outcome."""

    target_concept: str
    """Clinical description of the queried concept (organ, lesion, cell type, etc.)."""

    modality: str
    """Imaging modality (e.g. CT, MRI)."""

    anchor_organs: List[str]
    """List of organs that should be segmented first to localise the ROI."""

    roi_instructions: str
    """Free-form textual instructions on how to crop the ROI."""

    reasoning: str
    """Intermediate reasoning string for auditability."""

    raw_response: Dict
    """Original JSON returned by the LLM for traceability."""


DEFAULT_PLANS = {
    "bladder tumor": AnatomyPlan(
        target_concept="bladder tumor",
        modality="MRI",
        anchor_organs=["pelvis", "urinary bladder",
                       "uterus or prostate", "rectum"],
        roi_instructions=(
            "Use the bladder mask as the primary ROI. Expand it by ~10 mm to cover the wall "
            "and perivesical fat. Sample the contralateral inner bladder wall for the control region."
        ),
        reasoning=(
            "Pelvis bones define the search region. The bladder wall thickness relative to the "
            "pelvic outline helps detect asymmetric masses."
        ),
        raw_response={
            "anchor_organs": ["pelvis", "urinary bladder", "uterus or prostate", "rectum"],
            "roi_strategy": "expand bladder mask by 10 mm; include perivesical fat.",
            "control_sampling": "contralateral inner wall",
        },
    ),
    "pancreatic tumor": AnatomyPlan(
        target_concept="pancreatic tumor",
        modality="CT",
        anchor_organs=["stomach", "spleen",
                       "liver", "left kidney", "right kidney"],
        roi_instructions=(
            "Locate pancreas between stomach, spleen, and duodenum. Build ROI around pancreas "
            "with 15 mm padding; ensure inclusion of adjacent vessels for context."
        ),
        reasoning="Neighbouring organs triangulate the pancreas location even in OOD anatomies.",
        raw_response={
            "anchor_organs": ["stomach", "spleen", "liver", "left kidney", "right kidney"],
            "roi_strategy": "crop centred on pancreas with 15 mm padding",
        },
    ),
}


class AnatomyPlanner:
    """Wraps the OpenAI client and offers a resilient planning interface."""

    def __init__(self, config: LLMConfig, api_key: Optional[str] = None) -> None:
        self.config = config
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            # Without an API key we cannot call the remote LLM; warn and use templates.
            LOGGER.warning(
                "OPENAI_API_KEY is not set; falling back to deterministic templates."
            )
        self._client: Optional[OpenAI] = None

    def _lazy_client(self) -> Optional[OpenAI]:
        """Initialise the OpenAI client only when it is actually needed."""
        if not self.api_key:
            return None
        if self._client is None:
            self._client = OpenAI(api_key=self.api_key,
                                  base_url=self.config.base_url)
        return self._client

    def plan(
        self,
        target_concept: str,
        modality: str,
        study_context: Optional[Dict] = None,
    ) -> AnatomyPlan:
        """Request an LLM plan and convert it to :class:`AnatomyPlan`.

        Parameters
        ----------
        target_concept:
            User-specified concept (e.g. "bladder tumor", "hepatic vessel", "lymphocyte").
        modality:
            Imaging modality string; used for prompting and defaults.
        study_context:
            Optional metadata (patient position, suspected anchors) to guide the LLM.
        """
        normalised_target = target_concept.lower().strip()
        client = self._lazy_client()
        if client is None:
            # Offline mode – rely entirely on curated plans to keep the pipeline working.
            LOGGER.info("Using built-in template for target %s",
                        normalised_target)
            return self._template_plan(normalised_target, modality)

        llm_payload = self._build_prompt(
            normalised_target, modality, study_context)

        try:
            # Check if payload has stream=True to handle both modes
            is_streaming = llm_payload.get("stream", False)

            completion = client.chat.completions.create(**llm_payload)

            if is_streaming:
                # Collect streamed chunks into complete response
                content = ""
                for chunk in completion:
                    if chunk.choices[0].delta.content:
                        content += chunk.choices[0].delta.content
            else:
                # Non-streaming: direct access to message content
                content = completion.choices[0].message.content or "{}"

            LOGGER.debug("Raw LLM response: %s", content)

            # Use robust JSON extraction to handle markdown and other formats
            raw_json = _extract_json_from_llm_response(content)
            LOGGER.debug("Extracted JSON: %s", raw_json)

            plan = self._from_json(
                raw_json, target_concept=normalised_target, modality=modality
            )
            return plan
        except (Exception, json.JSONDecodeError, KeyError) as exc:  # noqa: BLE001
            # Any network or parsing issue triggers a graceful fallback to templates.
            LOGGER.error(
                "LLM planning failed (%s). Using fallback heuristics.", exc)
            return self._template_plan(normalised_target, modality)

    def _build_prompt(
        self,
        target_concept: str,
        modality: str,
        study_context: Optional[Dict],
    ) -> Dict:
        """Construct the request dictionary passed to the OpenAI client."""
        user_prompt = (
            "Target concept: {target}\n"
            "Modality: {modality}\n"
            "Context: {context}\n"
            "Return JSON with fields: anchor_organs (list of strings), reasoning (string), "
            "roi_instructions (string)."
        ).format(
            target=target_concept,
            modality=modality,
            context=json.dumps(study_context or {}),
        )

        return {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "messages": [
                {"role": "system", "content": self.config.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": True,
            # Qwen3模型通过enable_thinking参数控制思考过程（开源版默认True，商业版默认False）
            # 使用Qwen3开源版模型时，若未启用流式输出，请将下行取消注释，否则会报错
            # "extra_body": {"enable_thinking": False},
        }

    def _from_json(
        self, payload: Dict, target_concept: str, modality: str
    ) -> AnatomyPlan:
        """Map the LLM JSON output to :class:`AnatomyPlan`."""
        anchor_organs = [
            str(organ).lower().strip() for organ in payload.get("anchor_organs", [])
        ]
        roi_instructions = str(payload.get(
            "roi_instructions", "Focus on the target ROI"))
        reasoning = str(payload.get("reasoning", ""))
        if not anchor_organs:
            LOGGER.warning(
                "LLM response missing anchor organs; using fallback list.")
            anchor_organs = self._template_plan(
                target_concept, modality).anchor_organs
        return AnatomyPlan(
            target_concept=target_concept,
            modality=modality,
            anchor_organs=anchor_organs,
            roi_instructions=roi_instructions,
            reasoning=reasoning,
            raw_response=payload,
        )

    def _template_plan(self, target_concept: str, modality: str) -> AnatomyPlan:
        """Fallback templates for when the LLM cannot be reached."""
        if target_concept in DEFAULT_PLANS:
            template = DEFAULT_PLANS[target_concept]
            return AnatomyPlan(
                target_concept=target_concept,
                modality=modality or template.modality,
                anchor_organs=template.anchor_organs,
                roi_instructions=template.roi_instructions,
                reasoning=template.reasoning,
                raw_response=template.raw_response,
            )
        LOGGER.warning(
            "No template plan for %s; defaulting to generic abdominal anchors.",
            target_concept,
        )
        return AnatomyPlan(
            target_concept=target_concept,
            modality=modality,
            anchor_organs=["liver", "stomach", "spleen",
                           "left kidney", "right kidney"],
            roi_instructions="Crop around the anchors and include a 15 mm safety margin.",
            reasoning="Generic abdominal template.",
            raw_response={},
        )
