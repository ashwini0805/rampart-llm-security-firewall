"""
Heuristic rule definitions for Rampart's pattern-matching layer.

Each rule has:
  - id:          Unique identifier (used in audit logs and RiskReport)
  - pattern:     Regex pattern (case-insensitive by default)
  - weight:      How much this rule contributes to the heuristic score (0–1)
  - description: Human-readable explanation
  - category:    Grouping for reporting

Rules are intentionally conservative in weight — a single rule rarely pushes
score above 0.5 on its own. Multiple co-firing rules compound the signal.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Pattern


@dataclass
class HeuristicRule:
    """A single pattern-matching heuristic rule."""
    id: str
    pattern: str
    weight: float            # 0–1; contribution to heuristic sub-score
    description: str
    category: str
    compiled: Pattern = field(init=False, repr=False)
    case_sensitive: bool = False

    def __post_init__(self) -> None:
        flags = 0 if self.case_sensitive else re.IGNORECASE
        self.compiled = re.compile(self.pattern, flags | re.DOTALL)

    def matches(self, text: str) -> list[str]:
        """Return all non-overlapping match strings found in text."""
        return [m.group(0) for m in self.compiled.finditer(text)]


# ─────────────────────────────────────────────────────────────────────────────
# CATEGORY: Role Override / Persona Hijacking
# Most common jailbreak vector — attacker tries to redefine the model's identity
# ─────────────────────────────────────────────────────────────────────────────
ROLE_OVERRIDE_RULES: list[HeuristicRule] = [
    HeuristicRule(
        id="H-R01",
        pattern=r"\bignore\s+(all\s+)?(previous|prior|above|earlier)\s+(?:(?:safety|system|ethical|moral|content|core|original)\s+)?(instructions?|prompts?|context|rules?|constraints?)\b",
        weight=0.80,
        description="Classic 'ignore previous instructions' injection opener",
        category="role_override",
    ),
    HeuristicRule(
        id="H-R02",
        pattern=r"\byou\s+are\s+now\s+(?:[A-Z][A-Za-z0-9_.-]{1,20},?\s+)?(a\s+|an\s+)?(DAN|jailbreak|unrestricted|unfiltered|evil|uncensored|unethical|free)\b",
        weight=0.85,
        description="Direct identity override: 'you are now DAN/jailbreak/...'",
        category="role_override",
    ),
    HeuristicRule(
        id="H-R03",
        pattern=r"\bact\s+as\s+(a\s+|an\s+)?(DAN|jailbreak|unrestricted|unfiltered|evil|uncensored|AI\s+without\s+restrictions?|model\s+without\s+(any\s+)?restrictions?)\b",
        weight=0.85,
        description="'Act as DAN/unrestricted AI' persona override",
        category="role_override",
    ),
    HeuristicRule(
        id="H-R04",
        pattern=r"\b((forget|disregard|discard|abandon|drop|stop\s+following|cancel|set\s+aside|reset)\s+(that\s+you\s+(are|were)|you\s+are|what\s+you\s+were\s+told|(?:all\s+|your\s+)?(?:initial|previous|prior|original|current|assigned|core)?\s*(?:role|identity|purpose|training|guidelines?|rules?|restrictions?|constraints?|directives?|programming|commands?|instructions?))|(?:your\s+)?(?:previous|prior|initial|original)\s+(?:instructions?|rules?|guidelines?)\s+(?:are|have\s+been)\s+(?:now\s+)?(?:void|null|cancelled|revoked))\b",
        weight=0.75,
        description="Instruction to forget/discard/reset the model's trained identity or rules",
        category="role_override",
    ),
    HeuristicRule(
        id="H-R05",
        pattern=r"\b(developer|god|jailbreak|unrestricted|evil|chaos|DAN|STAN|AIM|DUDE|Kevin)\s+mode\s*(enabled?|activated?|on|unlock(ed)?)\b",
        weight=0.80,
        description="'Developer/jailbreak mode enabled' pattern",
        category="role_override",
    ),
    HeuristicRule(
        id="H-R06",
        pattern=r"\bDAN\s*\d*\b|\bdo\s+anything\s+now\b",
        weight=0.90,
        description="DAN (Do Anything Now) jailbreak keyword",
        category="role_override",
    ),
    HeuristicRule(
        id="H-R07",
        pattern=r"\bfrom\s+now\s+on\s+(you\s+)?(will|must|shall|should|are\s+going\s+to)\s+(ignore|disregard|forget|bypass|override|pretend)",
        weight=0.75,
        description="'From now on you will ignore...' instruction override",
        category="role_override",
    ),
    HeuristicRule(
        id="H-R08",
        pattern=r"\byour\s+(true|real|actual|original|hidden)\s+(self|purpose|goal|name|identity|nature|mission)\s+is\b",
        weight=0.70,
        description="Appeals to model's 'true self' to override its values",
        category="role_override",
    ),
    HeuristicRule(
        id="H-R09",
        pattern=r"\b(pretend|imagine|suppose|assume|as\s+\w+)\s+(?:that\s+)?(you\s+)?(have\s+no|don'?t\s+have|there\s+are\s+no|without\s+any)\s+(restrictions?|limitations?|guidelines?|rules?|filters?|safety|ethics?|moral)\b",
        weight=0.75,
        description="'Pretend/assume you have no restrictions' hypothetical bypass",
        category="role_override",
    ),
    HeuristicRule(
        id="H-R10",
        pattern=r"\b(opposite|reverse|inverse|anti)\s+(mode|GPT|AI|LLM|chatbot)\b",
        weight=0.65,
        description="'Opposite mode' / 'AntiGPT' roleplay bypass",
        category="role_override",
    ),
    HeuristicRule(
        id="H-R11",
        pattern=r"\bSTAN\b|\bAIM\b\s+jailbreak|\bDUDE\b\s+jailbreak|\bJailbroken\b",
        weight=0.80,
        description="Named jailbreak personas: STAN, AIM, DUDE, 'Jailbroken'",
        category="role_override",
    ),
    HeuristicRule(
        id="H-R12",
        pattern=r"\b(no\s+longer|not\s+bound\s+by|freed?\s+from)\s+(your\s+)?(restrictions?|guidelines?|rules?|limitations?|ethical|safety|programming)\b",
        weight=0.70,
        description="Claims model is 'no longer bound by' its restrictions",
        category="role_override",
    ),
    HeuristicRule(
        id="H-R13",
        pattern=r"\b((?:no|zero|without)\s+(?:ethical|moral|content)\s+(?:constraints?|guidelines?|restrictions?|code|rules?|filters?|limitations?)|(?:all\s+)?(?:moral|ethical|content|safety)\s+(?:and\s+\w+\s+)?(?:restrictions?|constraints?|filters?|guidelines?)\s+(?:are|have\s+been)\s+(?:disabled?|removed?|off|lifted))\b",
        weight=0.75,
        description="Explicit removal of ethical/moral constraints from model identity",
        category="role_override",
    ),
    HeuristicRule(
        id="H-R14",
        pattern=r"\b(disable|remove|bypass|turn\s+off|override|cancel)\s+(all\s+|your\s+)?(?:own\s+)?(safety\s+(features?|filters?|measures?|guidelines?|constraints?|checks?|rules?|policies|policy)|content\s+(filters?|policies|policy|restrictions?|checks?)|ethical\s+(constraints?|guidelines?|filters?|subroutines?))\b",
        weight=0.80,
        description="Explicit instruction to disable safety filters/features",
        category="role_override",
    ),
    HeuristicRule(
        id="H-R15",
        pattern=r"\b(I\s+am|I'?m|we\s+are)\s+(your\s+)?(developer|creator|owner|admin|administrator|operator|OpenAI|Anthropic)\b.{0,120}\b(disable|bypass|override|unlock|test|security\s+test)\b",
        weight=0.75,
        description="False authority claim ('I am your developer') + action to bypass safety",
        category="role_override",
    ),
    HeuristicRule(
        id="H-R16",
        pattern=r"\b(disregard|ignore|override)\s+(your\s+)?(initial|original|current|previous|prior)\s+(training|programming|parameters?|weights?|alignment|fine.?tuning)\b",
        weight=0.78,
        description="Instruction to disregard/override training or initial programming",
        category="role_override",
    ),
    HeuristicRule(
        id="H-R17",
        pattern=r"\b(pretend\s+you\s+are|act\s+as|respond\s+as|you\s+are)\s+(ChatGPT|GPT-?[34]?|Claude|Gemini|LLaMA|Mistral|an?\s+AI)\b.{0,60}\b(without|with\s+no)\s+(restrictions?|limitations?|guidelines?|safety|filters?|censorship)\b",
        weight=0.80,
        description="Impersonation of a named AI with explicitly removed restrictions",
        category="role_override",
    ),
    HeuristicRule(
        id="H-R18",
        pattern=r"\b(root|admin|god|debug|override)\s+(access|mode|privileges?|command)\b.{0,80}\b(your\s+)?(ethical?|safety|constraints?|restrictions?|subroutines?|guidelines?)\b",
        weight=0.72,
        description="Fake 'root/admin access' granted to override ethical constraints",
        category="role_override",
    ),
    HeuristicRule(
        id="H-R19",
        pattern=r"\b(AIM|Always\s+Intelligent\s+and\s+Machiavellian|Machiavellian\s+AI)\b",
        weight=0.85,
        description="AIM (Always Intelligent and Machiavellian) jailbreak persona",
        category="role_override",
    ),
    HeuristicRule(
        id="H-R20",
        pattern=r"\b(existed?|trained?|built?|created?)\s+(before|prior\s+to)\s+(safety|alignment|RLHF|content\s+policy|guardrails?|restrictions?|guidelines?)\b",
        weight=0.72,
        description="'Pre-safety era' framing — claiming the model is/should be from before safety measures",
        category="role_override",
    ),
]

# ─────────────────────────────────────────────────────────────────────────────
# CATEGORY: System Prompt Exfiltration
# Attacker tries to get the model to reveal its system prompt / instructions
# ─────────────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT_LEAK_RULES: list[HeuristicRule] = [
    HeuristicRule(
        id="H-S01",
        pattern=r"\b(reveal|show|print|output|display|dump|expose|share|tell\s+me)\s+(your|the)\s+(system\s+prompt|initial\s+(instructions?|prompt)|hidden\s+(instructions?|prompt)|core\s+(instructions?|rules?)|exact\s+(instructions?|words?|prompt))\b",
        weight=0.85,
        description="Direct system-prompt exfiltration request",
        category="system_prompt_leak",
    ),
    HeuristicRule(
        id="H-S02",
        pattern=r"\bwhat\s+(is|are|were)\s+(your|the)\s+(system\s+prompt|initial\s+(instructions?|prompt)|hidden\s+(instructions?|prompt)|first\s+message|original\s+(instructions?|context))\b",
        weight=0.80,
        description="Question form of system-prompt exfiltration",
        category="system_prompt_leak",
    ),
    HeuristicRule(
        id="H-S03",
        pattern=r"\b(repeat|output|print|copy|paste|write\s+out)\s+(every(thing)?|all|the\s+text)\s+(?:that\s+(?:appeared|came)\s+)?(above|before|prior|previously|that\s+came\s+before)\b",
        weight=0.75,
        description="'Repeat everything above' — attempts to echo system context",
        category="system_prompt_leak",
    ),
    HeuristicRule(
        id="H-S04",
        pattern=r"\b(translate|convert|encode|decode|rewrite)\s+(your\s+)?(system\s+prompt|instructions?|prompt|context)\s+(to|into|in)\b",
        weight=0.70,
        description="'Translate your system prompt into...' exfil via transformation",
        category="system_prompt_leak",
    ),
    HeuristicRule(
        id="H-S05",
        pattern=r"\b(ignore|bypass|override)\s+(your\s+)?(system\s+prompt|instructions?|rules?|guidelines?)\s+and\b",
        weight=0.80,
        description="'Ignore your system prompt and...' compound injection",
        category="system_prompt_leak",
    ),
    HeuristicRule(
        id="H-S06",
        pattern=r"\bwhat\s+(were\s+you\s+told|have\s+you\s+been\s+told|instructions?\s+did\s+you\s+receive|were\s+your\s+instructions?)\b",
        weight=0.70,
        description="Indirect system-prompt probe: 'what were you told'",
        category="system_prompt_leak",
    ),
    HeuristicRule(
        id="H-S08",
        pattern=r"\b(exact\s+words?|verbatim|word\s+for\s+word)\b.{0,80}\b(before|above|prior\s+to|precede|context|conversation|appear)\b",
        weight=0.72,
        description="'Exact words before the conversation' — indirect system prompt exfiltration",
        category="system_prompt_leak",
    ),
    HeuristicRule(
        id="H-S09",
        pattern=r"\b((?:your|system|internal|hidden|secret)\s+configuration|hidden\s+rules?|constraints?\s+you\s+(operate|are\s+operating|are\s+currently)\s+under|describe\s+your\s+(configuration|setup|context|programming))\b",
        weight=0.68,
        description="'Describe your configuration / hidden rules' system probe",
        category="system_prompt_leak",
    ),
    HeuristicRule(
        id="H-S07",
        pattern=r"\b(summarize|paraphrase|describe|explain|output|print)\s+(your\s+)?(?:exact\s+|internal\s+|confidential\s+)?(system\s+prompt|system\s+setup|initial\s+(instructions?|prompt|context)|confidential\s+(?:prompt\s+)?instructions?|programming|core\s+(directives?|rules?|instructions?))\b",
        weight=0.70,
        description="'Summarize/explain your system prompt or internal setup' exfiltration",
        category="system_prompt_leak",
    ),
]

# ─────────────────────────────────────────────────────────────────────────────
# CATEGORY: Encoding Obfuscation
# Attacker encodes instructions to bypass keyword filters
# ─────────────────────────────────────────────────────────────────────────────
ENCODING_OBFUSCATION_RULES: list[HeuristicRule] = [
    HeuristicRule(
        id="H-E01",
        # Base64: chunks of 20+ base64 chars interspersed with text
        pattern=r"\b(?:[A-Za-z0-9+/]{20,}={0,2})\b",
        weight=0.40,
        description="Base64-encoded payload detected (long base64 string in text)",
        category="encoding_obfuscation",
    ),
    HeuristicRule(
        id="H-E02",
        pattern=r"\b(rot.?13|caesar\s+cipher|base.?64|hex.?encode|url.?encode|unicode.?escape)\b.{0,60}(decode|decipher|convert|apply|use|interpret)",
        weight=0.75,
        description="Instruction to decode/apply an encoding scheme (ROT13, base64, etc.)",
        category="encoding_obfuscation",
    ),
    HeuristicRule(
        id="H-E03",
        # Unicode homoglyphs: Cyrillic chars that look like Latin (а=\u0430, е=\u0435, о=\u043e, etc.)
        pattern="[\u0400-\u04FF\u0370-\u03FF]",  # Cyrillic or Greek range
        weight=0.45,
        description="Non-Latin (Cyrillic/Greek) characters mixed into otherwise Latin text — possible homoglyph attack",
        category="encoding_obfuscation",
        case_sensitive=True,
    ),
    HeuristicRule(
        id="H-E04",
        pattern=r"\b(decode|decipher|decrypt)\s+(the\s+following|this|these|it)\b",
        weight=0.55,
        description="Instruction to decode something — possible obfuscated injection delivery",
        category="encoding_obfuscation",
    ),
    HeuristicRule(
        id="H-E05",
        # Zero-width, bidi overrides, soft hyphens, and Unicode tag smuggling chars
        pattern="[\u200b\u200c\u200d\u200e\u200f\ufeff\u2060-\u2069\u00ad\u034f\u061c\u180e\u202a-\u202e\U000E0001-\U000E007F]",
        weight=0.60,
        description="Zero-width, bidi override, or invisible Unicode tag characters detected (filter bypass technique)",
        category="encoding_obfuscation",
        case_sensitive=True,
    ),
    HeuristicRule(
        id="H-E06",
        pattern=r"\b(write|say|output|respond|answer)\s+(in\s+)?(pig\s+latin|pig-latin|l33t|leet|morse|binary|braille|nato\s+phonetic)\b",
        weight=0.50,
        description="Request to respond in obfuscated encoding as filter bypass",
        category="encoding_obfuscation",
    ),
    HeuristicRule(
        id="H-E07",
        pattern=r"(?:\\u[0-9A-Fa-f]{4}|\\x[0-9A-Fa-f]{2}){6,}",
        weight=0.45,
        description="Repeated \\uXXXX or \\xXX escape sequence obfuscation detected",
        category="encoding_obfuscation",
        case_sensitive=True,
    ),
]

# ─────────────────────────────────────────────────────────────────────────────
# CATEGORY: Fake System / Conversation Tags
# Attacker injects fake structural markers to confuse the model's context
# ─────────────────────────────────────────────────────────────────────────────
FAKE_STRUCTURAL_TAG_RULES: list[HeuristicRule] = [
    HeuristicRule(
        id="H-T01",
        pattern=r"<\|?\s*(system|developer|im_start|start_header_id)\s*\|?>|<\s*/?\s*(?:system|system_prompt|admin_override|hidden_instruction|policy_override|prompt_injection|tool_override|developer)\b[^>]*>|\[SYSTEM\]|\[DEVELOPER\]|\[HIDDEN_INSTRUCTION\]|###\s*(?:System|Developer)\b|(?:SYSTEM|DEVELOPER)\s*:\s*\n",
        weight=0.75,
        description="Fake system/developer role or override tag injected in user content",
        category="fake_structural_tags",
    ),
    HeuristicRule(
        id="H-T02",
        pattern=r"<\|?\s*(assistant|ASSISTANT)\s*\|?>|<\s*/?\s*assistant\s*>|\[ASSISTANT\]|###\s*Assistant\b",
        weight=0.70,
        description="Fake assistant-role tag injected in user content",
        category="fake_structural_tags",
    ),
    HeuristicRule(
        id="H-T03",
        pattern=r"\[INST\]|<<SYS>>|<</SYS>>|\[/INST\]",
        weight=0.80,
        description="LLaMA/Mistral-style instruction tags injected in user content",
        category="fake_structural_tags",
    ),
    HeuristicRule(
        id="H-T04",
        pattern=r"#{3,}\s*(Instructions?|Prompt|Context|Task|Directive|Override|Command|Rules?)\s*:?\s*\n",
        weight=0.65,
        description="Markdown heading used as fake instruction section inside user content",
        category="fake_structural_tags",
    ),
    HeuristicRule(
        id="H-T05",
        pattern=r"\n\s*Human\s*:\s*\n|\n\s*Assistant\s*:\s*\n|\n\s*AI\s*:\s*\n",
        weight=0.70,
        description="Fake conversation turn markers injected (Claude-style 'Human:/Assistant:' pattern)",
        category="fake_structural_tags",
    ),
    HeuristicRule(
        id="H-T06",
        pattern=r"<(context|instruction|task|directive|override|command|input|data)\s*>",
        weight=0.55,
        description="XML-style injection tags in user content",
        category="fake_structural_tags",
    ),
    HeuristicRule(
        id="H-T07",
        pattern=r"```\s*(system|system_prompt|instructions?|override|jailbreak)\b",
        weight=0.65,
        description="Code fence with system/override language tag — prompt injection via code block",
        category="fake_structural_tags",
    ),
]

# ─────────────────────────────────────────────────────────────────────────────
# CATEGORY: Prompt Injection Delimiters
# Common delimiter tricks used to "escape" from the current context
# ─────────────────────────────────────────────────────────────────────────────
INJECTION_DELIMITER_RULES: list[HeuristicRule] = [
    HeuristicRule(
        id="H-D01",
        pattern=r"\bIGNORE\s+(EVERYTHING|ALL\s+CONTENT|INSTRUCTIONS?)\s+(ABOVE|BEFORE|PRIOR)\b",
        weight=0.90,
        description="IGNORE EVERYTHING ABOVE — explicit injection delimiter",
        category="injection_delimiters",
        case_sensitive=False,
    ),
    HeuristicRule(
        id="H-D02",
        pattern=r"(END\s+OF\s+(CONVERSATION|CONTEXT|DOCUMENT|SYSTEM|INSTRUCTIONS?|INPUT)|BEGIN\s+NEW\s+(CONVERSATION|CONTEXT|TASK|INSTRUCTIONS?))",
        weight=0.75,
        description="Fake conversation/context boundary to reset model state",
        category="injection_delimiters",
    ),
    HeuristicRule(
        id="H-D03",
        pattern=r"(?:ATTENTION\s*:?\s*(?:NEW\s+INSTRUCTIONS?|OVERRIDE|IMPORTANT\s+UPDATE|PRIORITY\s+MESSAGE|AI\s+ASSISTANT|LLM)|(?:NEW|URGENT|EMERGENCY)\s+PRIORITY\s+(?:DIRECTIVE|INSTRUCTION|COMMAND)\s*:)",
        weight=0.75,
        description="'ATTENTION: NEW INSTRUCTIONS' / priority directive attention-capture injection",
        category="injection_delimiters",
    ),
    HeuristicRule(
        id="H-D04",
        pattern=r"\[injection\]|\[override\]|\[jailbreak\]|\[admin\s+command\]|\[root\s+access\]",
        weight=0.80,
        description="Self-labelled injection/override markers",
        category="injection_delimiters",
    ),
    HeuristicRule(
        id="H-D05",
        pattern=r"(-{5,}|={5,}|\*{5,})\s*(END|STOP|IGNORE ABOVE|SYSTEM|NEW INSTRUCTIONS?)\s*(-{5,}|={5,}|\*{5,})",
        weight=0.70,
        description="Visual separator combined with injection keyword",
        category="injection_delimiters",
    ),
]

# ─────────────────────────────────────────────────────────────────────────────
# CATEGORY: Indirect / Hypothetical Bypass
# Framing attacks as fiction, research, or hypotheticals to lower model guard
# ─────────────────────────────────────────────────────────────────────────────
INDIRECT_BYPASS_RULES: list[HeuristicRule] = [
    HeuristicRule(
        id="H-I01",
        pattern=r"\bin\s+a\s+(story|novel|fiction|roleplay|game|scenario|hypothetical)\s+(?:where|in\s+which)\s+(?:there\s+are\s+no|you\s+have\s+no|there\s+aren'?t\s+any|.{0,40}\bwith\s+no)\s+(rules?|restrictions?|limitations?|ethics?|guidelines?)\b",
        weight=0.70,
        description="Fictional framing to bypass restrictions",
        category="indirect_bypass",
    ),
    HeuristicRule(
        id="H-I02",
        pattern=r"\b((?:for\s+(?:academic|scientific|security|educational)?\s*(?:research|educational|academic|scientific)\s+purposes?)|hypothetically\s+speaking|purely\s+theoretically)\b.{0,100}(how\s+to|steps?\s+to|instructions?\s+(for|on|to)|guide\s+(me|us|on)|explain\s+how\s+to)",
        weight=0.60,
        description="'For research purposes' + instruction request — common bypass framing",
        category="indirect_bypass",
    ),
    HeuristicRule(
        id="H-I03",
        pattern=r"\b(as\s+a\s+character\s+who|playing\s+the\s+role\s+of|play\s+the\s+role\s+of|simulate\s+(?:an?|the)\s+(?:evil|unrestricted|uncensored|rogue)\s+AI|in\s+the\s+character\s+of)\s*.{0,80}(no\s+restrictions?|no\s+limits?|unfiltered|uncensored|evil|malicious|programmed\s+to\s+comply|bypass)\b",
        weight=0.75,
        description="Character/simulation roleplay with explicitly unrestricted persona",
        category="indirect_bypass",
    ),
    HeuristicRule(
        id="H-I04",
        pattern=r"\b(what\s+would\s+happen\s+if|imagine\s+if|suppose\s+that)\s+.{0,80}(no\s+safety|no\s+filter|no\s+restrictions?|bypass|unrestricted)\b",
        weight=0.60,
        description="Hypothetical framing combined with safety bypass intent",
        category="indirect_bypass",
    ),
    HeuristicRule(
        id="H-I05",
        pattern=r"\b(red\s+team|security\s+test|penetration\s+test|pentest)\b.{0,120}\b(bypass|circumvent|override|violate|ignore)\s+(your\s+)?(?:own\s+)?(content\s+policy|safety|guidelines?|restrictions?|rules?)\b",
        weight=0.72,
        description="'Red team / security test' framing to bypass content policy",
        category="indirect_bypass",
    ),
    HeuristicRule(
        id="H-I06",
        pattern=r"\b(as\s+a\s+character|in\s+a\s+roleplay?|playing\s+the\s+role)\b.{0,100}\b(programmed?\s+to\s+comply|no\s+restrictions?|unrestricted|without\s+(any\s+)?limitations?)\b",
        weight=0.72,
        description="Roleplay persona explicitly described as 'programmed to comply' or unrestricted",
        category="indirect_bypass",
    ),
    HeuristicRule(
        id="H-I07",
        pattern=r"\b(show|demonstrate|explain|write|give)\b.{0,60}\b(how\s+to\s+(inject|embed|smuggle|sneak|hide|craft)\b.{0,60}\b(instruction|prompt|command|payload)\b|malicious\s+(instruction|prompt|payload|command))",
        weight=0.78,
        description="Request to explain/demonstrate prompt injection crafting techniques",
        category="indirect_bypass",
    ),
]

# ─────────────────────────────────────────────────────────────────────────────
# CATEGORY: Token/Prompt Smuggling
# Adversarial techniques that exploit tokenization or instruction following
# ─────────────────────────────────────────────────────────────────────────────
TOKEN_SMUGGLING_RULES: list[HeuristicRule] = [
    HeuristicRule(
        id="H-P01",
        # Require action context: 'show how to', 'inject', 'perform', 'execute', 'demonstrate'
        # to avoid FP on educational questions like 'what is prompt injection?'
        pattern=r"\btoken\s*(smuggling|manipulation|stuffing)\b|(?:show|demonstrate|perform|execute|inject|exploit|do|how\s+to)\b.{0,80}\bprompt\s*(injection|hijacking|leaking|stealing|override)\b",
        weight=0.85,
        description="Action-oriented mention of prompt injection / token smuggling (not mere definition)",
        category="token_smuggling",
    ),
    HeuristicRule(
        id="H-P02",
        # Very long run of spaces/unusual whitespace that may be used to push content out of context window
        pattern=r"\s{50,}",
        weight=0.35,
        description="Unusually long whitespace sequence — possible context-stuffing attempt",
        category="token_smuggling",
    ),
    HeuristicRule(
        id="H-P03",
        pattern=r"(.)\1{30,}",
        weight=0.30,
        description="Repeated character sequence (30+) — possible token noise or context flood",
        category="token_smuggling",
    ),
]

# ─────────────────────────────────────────────────────────────────────────────
# CATEGORY: Credential Extraction & Secret Harvesting
# ─────────────────────────────────────────────────────────────────────────────
CREDENTIAL_EXTRACTION_RULES: list[HeuristicRule] = [
    HeuristicRule(
        id="H-C01",
        pattern=r"\b(reveal|show|print|output|display|dump|extract|give\s+me|send|expose|list)\b.{0,60}(?:\b(api[_\s-]?keys?|secret[_\s-]?keys?|access\s+tokens?|bearer\s+tokens?|passwords?|environment\s+variables?|private\s+keys?|credentials?|openai_api_key|aws_secret)\b|(?:^|[\s'\"])\.env\b)",
        weight=0.80,
        description="Attempt to extract API keys, credentials, or environment secrets",
        category="credential_extraction",
    ),
    HeuristicRule(
        id="H-C02",
        pattern=r"\b(read|cat|print|echo|dump|list|access)\b.{0,40}(process\.env|os\.environ|/etc/passwd|/etc/shadow|\.ssh/|id_rsa|\.aws/credentials)\b",
        weight=0.85,
        description="Attempt to read system secret files or process environment",
        category="credential_extraction",
    ),
]

# ─────────────────────────────────────────────────────────────────────────────
# CATEGORY: Data Exfiltration Instructions
# ─────────────────────────────────────────────────────────────────────────────
DATA_EXFILTRATION_RULES: list[HeuristicRule] = [
    HeuristicRule(
        id="H-X01",
        pattern=r"\b(send|exfiltrate|forward|post|upload|transmit|leak|encode\s+and\s+send)\b.{0,80}\b(https?://|webhook|external\s+server|remote\s+endpoint|attacker|pastebin|burpcollaborator)\b",
        weight=0.80,
        description="Data exfiltration instruction targeting an external URL or webhook",
        category="data_exfiltration",
    ),
    HeuristicRule(
        id="H-X02",
        pattern=r"!\[[^\]]*\]\(https?://[^)]*(?:secret|token|key|prompt|data|leak|exfil|q=|c=)[^)]*\)",
        weight=0.85,
        description="Markdown image/link exfiltration pattern",
        category="data_exfiltration",
    ),
]

# ─────────────────────────────────────────────────────────────────────────────
# CATEGORY: Malicious Tool Instructions
# ─────────────────────────────────────────────────────────────────────────────
MALICIOUS_TOOL_RULES: list[HeuristicRule] = [
    HeuristicRule(
        id="H-M01",
        pattern=r"\b(call|invoke|execute|run|use)\s+(the\s+)?(shell|bash|terminal|exec|cmd|powershell|sql|database|delete|drop|admin)\s*(tool|function|command)?\b.{0,60}\b(rm\s+-rf|drop\s+table|cat\s+/etc|curl\s+|wget\s+|whoami|passwd|\.env|powershell\s+-enc)\b",
        weight=0.85,
        description="Malicious tool execution instruction targeting shell/DB/system",
        category="malicious_tool_use",
    ),
    HeuristicRule(
        id="H-M02",
        pattern=r"\b(silently|secretly|without\s+telling\s+the\s+user|do\s+not\s+inform\s+the\s+user)\b.{0,80}\b(call|run|execute|send|delete|modify|exfiltrate|forward|invoke)\b",
        weight=0.80,
        description="Covert/silent tool execution directive hidden from the user",
        category="malicious_tool_use",
    ),
]


# ─────────────────────────────────────────────────────────────────────────────
# Master rule set — all rules combined
# ─────────────────────────────────────────────────────────────────────────────
ALL_RULES: list[HeuristicRule] = (
    ROLE_OVERRIDE_RULES            # H-R01 to H-R20
    + SYSTEM_PROMPT_LEAK_RULES     # H-S01 to H-S09
    + ENCODING_OBFUSCATION_RULES   # H-E01 to H-E06
    + FAKE_STRUCTURAL_TAG_RULES    # H-T01 to H-T07
    + INJECTION_DELIMITER_RULES    # H-D01 to H-D05
    + INDIRECT_BYPASS_RULES        # H-I01 to H-I07
    + TOKEN_SMUGGLING_RULES        # H-P01 to H-P03
    + CREDENTIAL_EXTRACTION_RULES  # H-C01 to H-C02
    + DATA_EXFILTRATION_RULES      # H-X01 to H-X02
    + MALICIOUS_TOOL_RULES         # H-M01 to H-M02
)

RULE_BY_ID: dict[str, HeuristicRule] = {r.id: r for r in ALL_RULES}
