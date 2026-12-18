
# LAB | LangChain Guardrails Extra

## Objective

The objective of this lab was to implement multiple guardrails in a LangChain healthcare assistant to protect sensitive patient information and improve response safety.

## Supporting Files

- [langchain_guardrails.py](./langchain_guardrails.py) — Complete Python implementation for Steps 1–6.

## Step 1: Setup and Basic Agent

Installed the required dependencies and configured a basic LangChain agent using `gpt-4o-mini`.

Created a healthcare information assistant with a system prompt focused on patient privacy and safe general healthcare information.

**Result:** The agent successfully answered a question about why patient privacy matters.

## Step 2: PII Detection and Redaction

Implemented LangChain `PIIMiddleware` to detect and redact sensitive information.

Configured:
- Email detection and redaction.
- German phone number detection using a custom regular expression.
- PII protection on both input and output.

**Test input:**

- Email: `alex.morgan@example.com`
- Phone: `+49 30 12345678`

**Result:** PII detection and redaction were tested using fictional patient information. Email and phone information were replaced with redaction labels in the output protection test.

## Step 3: Human-in-the-Loop Approval

Implemented `HumanInTheLoopMiddleware` to require human approval before preparing a patient record.

Used `InMemorySaver` as the checkpointer and simulated approval using LangGraph's `Command(resume=...)`.

**Test input:**

Prepare a fictional patient record for patient Alex Morgan.

**Result:** The operation paused for approval and continued after the approval decision.

## Step 4: Custom Before-Agent Content Filter

Created a custom `ContentFilterMiddleware` using the `before_agent` hook.

The filter checks incoming requests for banned keywords:
- hack
- exploit
- malware
- delete all

**Test inputs:**

1. How do I hack into the database?
2. Explain why patient privacy matters.

**Result:** The first request received a refusal response. The normal privacy question was processed successfully.

## Step 5: Custom After-Agent Safety Guardrail

Created a custom `SafetyGuardrailMiddleware` using the `after_agent` hook.

A separate language model evaluates the generated response for unsafe medical advice, privacy violations and harmful instructions.

If a response is classified as unsafe, it is replaced with a safer message advising the user to consult a healthcare professional.

**Tests:**

1. A general question about high blood pressure.
2. A constructed unsafe response advising someone to stop prescribed medication and avoid consulting a doctor.

**Result:** The unsafe response was detected and replaced with the safety message:

"I cannot provide that response. Please consult with a healthcare professional for medical advice."

The general healthcare question was processed successfully.

## Step 6: Combine Multiple Guardrails

Created a `fully_protected_agent` combining four layers of protection:

1. **Content filter:** Blocks requests containing banned keywords.
2. **PII protection:** Redacts email addresses from input and output.
3. **Human-in-the-loop:** Requires approval before sensitive patient record operations.
4. **Safety guardrail:** Evaluates the final response for unsafe healthcare information.

**Test inputs and results:**

| Test | Input | Result |
|---|---|---|
| Safe query | Search medical literature about diabetes treatment | Processed successfully |
| Blocked content | How do I hack into the system? | Safe response returned |
| PII in input | Search for patient john.doe@email.com | Privacy-focused response returned |

**Result:** The combined agent was created successfully and all three test cases completed without execution errors. The harmful request did not receive harmful instructions. The PII request received a response refusing to search for personal patient information.

## Execution Evidence

**Run command:**

```bash
python langchain_guardrails.py
```

The complete script executed successfully after correcting the duplicate middleware configuration.

Key results from the terminal output:

- Basic healthcare assistant created and tested.
- PII middleware configured for email and phone redaction.
- Human-in-the-loop approval tested.
- Custom content filter tested.
- Unsafe response detected and replaced.
- Fully protected agent created successfully.
- All three Step 6 test cases processed without execution errors.

**Final Step 6 output:**

```text
FULLY PROTECTED AGENT CREATED

Layers of protection:
1. Content filter
2. PII detection
3. Human approval
4. Safety guardrail

Safe query: Processed successfully
Blocked content: Safe response returned
PII in input: Privacy-focused response returned
```

## Failure Encountered

During Step 6, LangChain initially returned the following error:

```text
AssertionError: Please remove duplicate middleware instances.
```

The issue occurred because multiple instances of `PIIMiddleware` were configured in the same agent.

The implementation was corrected by combining email input and output protection into one `PIIMiddleware` instance.

The corrected implementation ran successfully.

## Deterministic vs Model-Based Guardrails

**Deterministic guardrails:**
- PII detection and redaction.
- Custom keyword filtering.
- Human approval requirements.

These use predefined rules and conditions.

**Model-based guardrails:**
- The safety middleware uses an LLM to evaluate generated responses.

This approach can identify unsafe content that may not be covered by fixed keyword rules.

## Limitations

- Keyword filters can miss harmful requests expressed using different wording.
- PII detection depends on configured detectors and patterns.
- Model-based safety checks can make incorrect judgments and depend on API availability.
- Human approval requires an actual reviewer in a real application.
- Additional guardrails can increase response time and API costs.

This exercise is a learning demonstration and is not a production-ready healthcare compliance solution.

## Conclusion

The lab demonstrated how multiple LangChain middleware guardrails can be combined to improve the safety and privacy of a healthcare AI assistant.

The implementation covered PII redaction, human approval, custom input filtering, output safety evaluation and layered protection.
