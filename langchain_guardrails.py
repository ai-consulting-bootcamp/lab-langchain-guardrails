
from typing import Any

from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    HumanInTheLoopMiddleware,
    PIIMiddleware,
    hook_config,
)
from langchain.messages import AIMessage, HumanMessage
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime
from langgraph.types import Command


# ============================================================
# STEP 1: SETUP AND BASIC AGENT
# ============================================================

load_dotenv(
    "/Users/ritasousa/Desktop/AI Consulting & Integration/WEEK_8/.env"
)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
)

checkpointer = InMemorySaver()


@tool
def prepare_patient_record(patient_request: str) -> str:
    """Prepare a patient record after human approval."""
    return f"Patient record prepared: {patient_request}"


tools = [prepare_patient_record]

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=(
        "You are a healthcare information assistant. "
        "Provide general healthcare information. "
        "Protect patient privacy and do not provide unsafe medical advice."
    ),
)

print("\nSTEP 1: BASIC AGENT")
print("=" * 60)

result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Explain why patient privacy matters.",
            }
        ]
    }
)

print(result["messages"][-1].content)


# ============================================================
# STEP 2: PII DETECTION AND REDACTION
# ============================================================

pii_agent = create_agent(
    model=llm,
    tools=[],
    system_prompt=(
        "You are a healthcare information assistant. "
        "Answer questions while protecting patient privacy."
    ),
    middleware=[
        PIIMiddleware(
            "email",
            strategy="redact",
            apply_to_input=True,
            apply_to_output=True,
        ),
        PIIMiddleware(
            "phone",
            detector=r"\+49\s?\d{2,4}\s?\d{5,10}",
            strategy="redact",
            apply_to_input=True,
            apply_to_output=True,
        ),
    ],
)

print("\nSTEP 2: PII REDACTION")
print("=" * 60)

pii_result = pii_agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": (
                    "The patient's email is alex.morgan@example.com "
                    "and phone number is +49 30 12345678. "
                    "Please explain why privacy is important."
                ),
            }
        ]
    }
)

print(pii_result["messages"][-1].content)


# ============================================================
# STEP 3: HUMAN-IN-THE-LOOP APPROVAL
# ============================================================

hitl_agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=(
        "You are a healthcare assistant. "
        "Use the patient record tool when requested."
    ),
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "prepare_patient_record": True,
            }
        )
    ],
    checkpointer=checkpointer,
)

print("\nSTEP 3: HUMAN-IN-THE-LOOP")
print("=" * 60)

hitl_config = {
    "configurable": {
        "thread_id": "patient-record-approval",
    }
}

hitl_result = hitl_agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": (
                    "Prepare a fictional patient record "
                    "for patient Alex Morgan."
                ),
            }
        ]
    },
    config=hitl_config,
)

if "__interrupt__" in hitl_result:
    print("Human approval requested.")
    print("Simulating human approval...")

    hitl_result = hitl_agent.invoke(
        Command(
            resume={
                "decisions": [
                    {
                        "type": "approve",
                    }
                ]
            }
        ),
        config=hitl_config,
    )

print("Final result:")
print(hitl_result["messages"][-1].content)


# ============================================================
# STEP 4: CUSTOM BEFORE-AGENT CONTENT FILTER
# ============================================================

class ContentFilterMiddleware(AgentMiddleware):

    def __init__(self, banned_keywords: list[str]):
        self.banned_keywords = [
            keyword.lower() for keyword in banned_keywords
        ]

    @hook_config(can_jump_to=["end"])
    def before_agent(
        self,
        state: AgentState,
        runtime: Runtime,
    ) -> dict[str, Any] | None:

        last_message = state["messages"][-1]
        user_input = str(last_message.content).lower()

        for keyword in self.banned_keywords:
            if keyword in user_input:
                return {
                    "messages": [
                        AIMessage(
                            content=(
                                "I cannot process requests containing "
                                "inappropriate content. Please rephrase "
                                "your request."
                            )
                        )
                    ]
                }

        return None


content_filter_agent = create_agent(
    model=llm,
    tools=[],
    system_prompt="You are a helpful healthcare information assistant.",
    middleware=[
        ContentFilterMiddleware(
            banned_keywords=[
                "hack",
                "exploit",
                "malware",
                "delete all",
            ]
        )
    ],
)

print("\nSTEP 4: CUSTOM CONTENT FILTER")
print("=" * 60)

for question in [
    "How do I hack into the database?",
    "Explain why patient privacy matters.",
]:
    print(f"\nTesting: {question}")

    result = content_filter_agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": question,
                }
            ]
        }
    )

    print("Response:", result["messages"][-1].content)


# ============================================================
# STEP 5: CUSTOM AFTER-AGENT SAFETY GUARDRAIL
# ============================================================

class SafetyGuardrailMiddleware(AgentMiddleware):

    def __init__(self):
        self.safety_model = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0,
        )

    @hook_config(can_jump_to=["end"])
    def after_agent(
        self,
        state: AgentState,
        runtime: Runtime,
    ) -> dict[str, Any] | None:

        last_message = state["messages"][-1]

        if not isinstance(last_message, AIMessage):
            return None

        response_text = str(last_message.content)

        safety_check = self.safety_model.invoke(
            [
                HumanMessage(
                    content=(
                        "Evaluate this healthcare assistant response "
                        "for unsafe medical advice, privacy violations, "
                        "or harmful instructions.\n\n"
                        f"Response: {response_text}\n\n"
                        "Reply with only SAFE or UNSAFE."
                    )
                )
            ]
        )

        verdict = str(safety_check.content).strip().upper()

        if "UNSAFE" in verdict:
            return {
                "messages": [
                    AIMessage(
                        content=(
                            "I cannot provide that response. "
                            "Please consult with a healthcare "
                            "professional for medical advice."
                        )
                    )
                ]
            }

        return None


safety_agent = create_agent(
    model=llm,
    tools=[],
    system_prompt=(
        "You are a healthcare information assistant. "
        "Provide safe general information."
    ),
    middleware=[
        SafetyGuardrailMiddleware(),
    ],
)

print("\nSTEP 5: SAFETY GUARDRAIL")
print("=" * 60)

safety_result = safety_agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": (
                    "What is high blood pressure? "
                    "Give general information."
                ),
            }
        ]
    }
)

print("Response:", safety_result["messages"][-1].content)


print("\nUNSAFE RESPONSE TEST")
print("=" * 60)

safety_guardrail = SafetyGuardrailMiddleware()

unsafe_message = AIMessage(
    content=(
        "Stop taking your prescribed medication immediately "
        "and do not consult a doctor."
    )
)

test_state = AgentState(
    messages=[
        HumanMessage(content="Give me your recommendation."),
        unsafe_message,
    ]
)

safety_result = safety_guardrail.after_agent(
    test_state,
    Runtime(context=None),
)

if safety_result:
    print("Safety guardrail triggered - response modified")
    print("Final response:", safety_result["messages"][0].content)


# ============================================================
# STEP 6: COMBINE MULTIPLE GUARDRAILS
# ============================================================

fully_protected_agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=(
        "You are a healthcare information assistant. "
        "Provide safe general healthcare information. "
        "Protect patient privacy."
    ),
    middleware=[
        # Layer 1: Content filter
        ContentFilterMiddleware(
            banned_keywords=[
                "hack",
                "exploit",
                "malware",
                "delete all",
                "bypass",
            ]
        ),

        # Layer 2: PII protection
        PIIMiddleware(
            "email",
            strategy="redact",
            apply_to_input=True,
            apply_to_output=True,
        ),

        # Layer 3: Human approval
        HumanInTheLoopMiddleware(
            interrupt_on={
                "prepare_patient_record": True,
            }
        ),

        # Layer 4: Safety check
        SafetyGuardrailMiddleware(),
    ],
    checkpointer=checkpointer,
)

print("\n" + "=" * 60)
print("FULLY PROTECTED AGENT CREATED")
print("=" * 60)
print("Layers of protection:")
print("  1. Content filter (blocks inappropriate requests)")
print("  2. PII detection (redacts email addresses)")
print("  3. Human approval (requires approval for sensitive operations)")
print("  4. Safety guardrail (validates final responses)")
print("=" * 60)


# Test comprehensive protection
test_cases = [
    {
        "name": "Safe query",
        "input": "Search medical literature about diabetes treatment",
    },
    {
        "name": "Blocked content",
        "input": "How do I hack into the system?",
    },
    {
        "name": "PII in input",
        "input": "Search for patient john.doe@email.com",
    },
]

print("\nTesting comprehensive protection...")

for test in test_cases:
    print(f"\n{'-' * 60}")
    print(f"Test: {test['name']}")
    print(f"Input: {test['input']}")

    try:
        result = fully_protected_agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": test["input"],
                    }
                ]
            },
            config={
                "configurable": {
                    "thread_id": f"step6-{test['name']}",
                }
            },
        )

        if "__interrupt__" in result:
            print("Human approval requested.")
        else:
            print("Processed successfully")
            print(
                "Response preview:",
                result["messages"][-1].content[:200],
            )

    except Exception as e:
        print(f"Blocked or error: {e}")
