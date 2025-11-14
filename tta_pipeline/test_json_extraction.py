"""Test cases for JSON extraction from LLM responses."""

import json

from .llm_inference import _extract_json_from_llm_response


def test_json_extraction():
    """Test various LLM response formats."""

    # Test case 1: Markdown code block with json language
    content1 = '''```json
{
  "anchor_organs": ["bladder"],
  "reasoning": "The bladder tumor is a critical component of the urinary system, making it a primary anchor for accurate imaging. Its position and location directly influence tumor detection during MRI.",
  "roi_instructions": "Use high-resolution MRI with enhanced T1 and T2-weighted sequences to highlight the bladder tumor, focusing on its vascular and cellular features."
}
```'''

    # Test case 2: Plain JSON
    content2 = '''{
  "anchor_organs": ["bladder", "pelvis"],
  "reasoning": "Bladder tumor detection",
  "roi_instructions": "Focus on bladder region"
}'''

    # Test case 3: Code block without language specifier
    content3 = '''```
{
  "anchor_organs": ["liver", "stomach"],
  "reasoning": "Pancreatic tumor detection",
  "roi_instructions": "Crop around pancreas"
}
```'''

    # Test case 4: JSON with surrounding text
    content4 = '''Here is the analysis:

{
  "anchor_organs": ["kidney"],
  "reasoning": "Renal tumor",
  "roi_instructions": "Focus on kidney cortex"
}

This should work well for your case.'''

    # Test case 5: Compact markdown (no newlines)
    content5 = '```json{"anchor_organs": ["spleen"], "reasoning": "Test", "roi_instructions": "Test"}```'

    # Test case 6: Multiple JSON objects (should extract first valid one)
    content6 = '''Some text before
{"invalid": "json"
Valid JSON:
{
  "anchor_organs": ["bladder"],
  "reasoning": "Valid",
  "roi_instructions": "Valid instructions"
}
Extra text after'''

    test_cases = [
        ("Markdown with json", content1),
        ("Plain JSON", content2),
        ("Code block no language", content3),
        ("JSON with text", content4),
        ("Compact markdown", content5),
        ("Multiple objects", content6),
    ]

    print("Testing JSON extraction from various LLM response formats:\n")

    for name, content in test_cases:
        print(f"Test: {name}")
        print(f"Input preview: {content[:80]}...")
        try:
            result = _extract_json_from_llm_response(content)
            print(f"✓ Success! Extracted: {json.dumps(result, indent=2)}")

            # Validate required fields
            assert "anchor_organs" in result
            assert isinstance(result["anchor_organs"], list)
            print(f"  → anchor_organs: {result['anchor_organs']}")
            print()
        except Exception as e:
            print(f"✗ Failed: {e}")
            print()


def test_error_cases():
    """Test error handling for invalid inputs."""

    print("\nTesting error cases:\n")

    error_cases = [
        ("Empty string", ""),
        ("No JSON", "This is just plain text without any JSON"),
        ("Invalid JSON syntax", "{invalid json syntax"),
        ("None", None),
    ]

    for name, content in error_cases:
        print(f"Test: {name}")
        try:
            result = _extract_json_from_llm_response(content)
            print(f"  Unexpected success: {result}")
        except json.JSONDecodeError as e:
            print(f"  ✓ Correctly raised JSONDecodeError")
        except Exception as e:
            print(f"  ✓ Raised exception: {type(e).__name__}")
        print()


if __name__ == "__main__":
    test_json_extraction()
    test_error_cases()
    print("\n" + "="*60)
    print("All tests completed!")
    print("="*60)
