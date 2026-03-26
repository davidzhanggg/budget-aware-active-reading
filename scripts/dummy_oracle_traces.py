#!/usr/bin/env python3
"""
Oracle Trace Data Format & Dummy Dataset Generator

This module defines the expected format for Oracle Traces used in
Supervised Fine-Tuning (SFT) of the Active Reader agent.

An Oracle Trace is a demonstration of the *correct* sequence of actions:
the model sees a question + menu of chunk gists, then executes
READ(chunk_i) / THINK / ANSWER actions to arrive at the gold answer
while reading only the gold-evidence paragraphs.

DATA FORMAT (for data pipeline):
==========================================
Each trace is a dict with:
{
    "qid":       str,          # HotpotQA question ID
    "question":  str,          # The question text
    "menu":      list[dict],   # Chunk gists the agent sees initially
                               #   each: {"idx": int, "title": str, "gist": str, "full_text": str}
    "gold_chunks": list[int],  # Indices of the gold-evidence chunks (from menu)
    "answer":    str,           # Gold answer
    "trace":     str,           # The full oracle action sequence (formatted text)
}

The `trace` field is what the model learns to generate during SFT.
"""

from typing import List, Dict

# ============================================================================
# SYSTEM PROMPT (shared across training and inference)
# ============================================================================

SYSTEM_PROMPT = (
    "You are an Active Reader agent. You are given a question and a menu of "
    "document chunks (title + first sentence). You have a limited token budget.\n\n"
    "Your actions:\n"
    "- READ_<i>: Read the full content of chunk i (costs tokens)\n"
    "- THINK: Reason about what you have read so far\n"
    "- ANSWER: <your answer>: Provide your final answer and stop\n\n"
    "Be efficient: only read chunks that are likely relevant to the question. "
    "Read as few chunks as possible while still answering correctly."
)


# ============================================================================
# FORMATTING HELPERS
# ============================================================================

def format_menu(menu: List[Dict]) -> str:
    """Format chunk menu for the user prompt."""
    lines = []
    for item in menu:
        lines.append(f"[Chunk {item['idx']}] {item['title']}: {item['gist']}")
    return "\n".join(lines)


def format_user_prompt(question: str, menu: List[Dict]) -> str:
    """Format the full user prompt (question + menu)."""
    menu_text = format_menu(menu)
    return f"Question: {question}\n\nAvailable chunks:\n{menu_text}"


def format_oracle_trace(
    menu: List[Dict],
    gold_chunk_indices: List[int],
    answer: str,
) -> str:
    """
    Build the oracle action sequence that the model should learn to generate.

    The oracle reads only gold chunks, thinks, then answers.
    """
    parts = []

    # Read each gold chunk
    for idx in gold_chunk_indices:
        chunk = next(c for c in menu if c["idx"] == idx)
        parts.append(f"READ_{idx}")
        parts.append(f"[Content of Chunk {idx}]: {chunk['full_text']}")

    # Think step
    parts.append("THINK")
    parts.append(
        f"Based on the retrieved chunks, I can determine the answer to the question."
    )

    # Answer
    parts.append(f"ANSWER: {answer}")

    return "\n".join(parts)


def trace_to_chat_messages(trace_dict: Dict) -> List[Dict[str, str]]:
    """
    Convert an oracle trace dict into Llama-3 chat format messages.

    Returns list of {"role": ..., "content": ...} dicts ready for
    tokenizer.apply_chat_template().
    """
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_user_prompt(trace_dict["question"], trace_dict["menu"])},
        {"role": "assistant", "content": trace_dict["trace"]},
    ]


# ============================================================================
# DUMMY DATASET
# ============================================================================

DUMMY_ORACLE_TRACES = [
    {
        "qid": "dummy_001",
        "question": "What is the capital of France and what famous tower is located there?",
        "menu": [
            {"idx": 0, "title": "France", "gist": "France is a country in Western Europe.", "full_text": "France is a country in Western Europe. Its capital is Paris, which is the largest city in the country. France is known for its culture, cuisine, and history."},
            {"idx": 1, "title": "Eiffel Tower", "gist": "The Eiffel Tower is a wrought-iron lattice tower.", "full_text": "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris. It was constructed from 1887 to 1889 as the centerpiece of the 1889 World's Fair."},
            {"idx": 2, "title": "Germany", "gist": "Germany is a country in Central Europe.", "full_text": "Germany is a country in Central Europe. Its capital is Berlin. Germany is the most populous member state of the European Union."},
            {"idx": 3, "title": "London Eye", "gist": "The London Eye is a cantilevered observation wheel.", "full_text": "The London Eye is a cantilevered observation wheel on the South Bank of the River Thames in London."},
        ],
        "gold_chunks": [0, 1],
        "answer": "Paris is the capital of France and the Eiffel Tower is located there.",
    },
    {
        "qid": "dummy_002",
        "question": "Who wrote Romeo and Juliet and in which century?",
        "menu": [
            {"idx": 0, "title": "William Shakespeare", "gist": "William Shakespeare was an English playwright.", "full_text": "William Shakespeare was an English playwright and poet who lived from 1564 to 1616. He is widely regarded as the greatest writer in the English language."},
            {"idx": 1, "title": "Romeo and Juliet", "gist": "Romeo and Juliet is a tragedy written by Shakespeare.", "full_text": "Romeo and Juliet is a tragedy written by William Shakespeare early in his career. It was written around 1594-1596, during the 16th century."},
            {"idx": 2, "title": "Charles Dickens", "gist": "Charles Dickens was an English writer.", "full_text": "Charles Dickens was an English writer and social critic. He created some of the world's best-known fictional characters."},
            {"idx": 3, "title": "Hamlet", "gist": "Hamlet is a tragedy by William Shakespeare.", "full_text": "Hamlet is a tragedy by William Shakespeare. It is Shakespeare's longest play and is considered among the most powerful and influential works of world literature."},
        ],
        "gold_chunks": [0, 1],
        "answer": "William Shakespeare wrote Romeo and Juliet in the 16th century.",
    },
    {
        "qid": "dummy_003",
        "question": "What is photosynthesis and which molecule does it produce?",
        "menu": [
            {"idx": 0, "title": "Photosynthesis", "gist": "Photosynthesis is a process used by plants.", "full_text": "Photosynthesis is a process used by plants and other organisms to convert light energy into chemical energy. This chemical energy is stored in glucose molecules."},
            {"idx": 1, "title": "Cellular Respiration", "gist": "Cellular respiration is a set of metabolic reactions.", "full_text": "Cellular respiration is a set of metabolic reactions that take place in the cells of organisms to convert biochemical energy from nutrients into ATP."},
            {"idx": 2, "title": "Chlorophyll", "gist": "Chlorophyll is a green pigment found in plants.", "full_text": "Chlorophyll is a green pigment found in cyanobacteria and the chloroplasts of algae and plants. It is essential for photosynthesis, allowing plants to absorb energy from light."},
            {"idx": 3, "title": "Mitochondria", "gist": "Mitochondria are membrane-bound organelles.", "full_text": "Mitochondria are membrane-bound organelles found in the cytoplasm of eukaryotic cells. They generate most of the cell's supply of ATP."},
        ],
        "gold_chunks": [0, 2],
        "answer": "Photosynthesis is a process by which plants convert light energy into chemical energy, producing glucose.",
    },
    {
        "qid": "dummy_004",
        "question": "When did World War II end and which event marked its conclusion in the Pacific?",
        "menu": [
            {"idx": 0, "title": "World War II", "gist": "World War II was a global conflict lasting from 1939 to 1945.", "full_text": "World War II was a global conflict that lasted from 1939 to 1945. It involved the vast majority of the world's countries and resulted in an estimated 70-85 million fatalities."},
            {"idx": 1, "title": "Atomic bombings", "gist": "The United States detonated two atomic bombs over Japan.", "full_text": "The United States detonated two atomic bombs over the Japanese cities of Hiroshima and Nagasaki in August 1945. The bombings led to Japan's unconditional surrender, marking the end of WWII in the Pacific."},
            {"idx": 2, "title": "D-Day", "gist": "D-Day was the Allied invasion of Normandy.", "full_text": "D-Day, June 6 1944, was the Allied invasion of Normandy in Operation Overlord. It was the largest seaborne invasion in history."},
            {"idx": 3, "title": "Cold War", "gist": "The Cold War was a period of geopolitical tension.", "full_text": "The Cold War was a period of geopolitical tension between the United States and the Soviet Union from 1947 to 1991."},
        ],
        "gold_chunks": [0, 1],
        "answer": "World War II ended in 1945. The atomic bombings of Hiroshima and Nagasaki marked its conclusion in the Pacific.",
    },
    {
        "qid": "dummy_005",
        "question": "What programming language was Python named after and who created it?",
        "menu": [
            {"idx": 0, "title": "Python (programming)", "gist": "Python is a high-level programming language.", "full_text": "Python is a high-level general-purpose programming language created by Guido van Rossum. It was first released in 1991 and emphasizes code readability."},
            {"idx": 1, "title": "Monty Python", "gist": "Monty Python was a British comedy group.", "full_text": "Monty Python was a British surreal comedy group. The programming language Python was named after the BBC comedy series Monty Python's Flying Circus."},
            {"idx": 2, "title": "Java (programming)", "gist": "Java is a high-level programming language.", "full_text": "Java is a high-level, class-based, object-oriented programming language designed by James Gosling at Sun Microsystems."},
            {"idx": 3, "title": "Guido van Rossum", "gist": "Guido van Rossum is a Dutch programmer.", "full_text": "Guido van Rossum is a Dutch programmer best known as the creator of the Python programming language. He served as Python's lead developer until 2018."},
        ],
        "gold_chunks": [0, 1],
        "answer": "Python was named after Monty Python's Flying Circus and was created by Guido van Rossum.",
    },
    {
        "qid": "dummy_006",
        "question": "What is the largest planet in our solar system and how many moons does it have?",
        "menu": [
            {"idx": 0, "title": "Jupiter", "gist": "Jupiter is the fifth planet from the Sun.", "full_text": "Jupiter is the fifth planet from the Sun and the largest in the Solar System. It is a gas giant with a mass more than two and a half times that of all other planets combined. Jupiter has 95 known moons."},
            {"idx": 1, "title": "Saturn", "gist": "Saturn is the sixth planet from the Sun.", "full_text": "Saturn is the sixth planet from the Sun and the second-largest in the Solar System. It is known for its prominent ring system."},
            {"idx": 2, "title": "Mars", "gist": "Mars is the fourth planet from the Sun.", "full_text": "Mars is the fourth planet from the Sun. It is often called the Red Planet due to its reddish appearance."},
            {"idx": 3, "title": "Solar System", "gist": "The Solar System consists of the Sun and objects bound to it.", "full_text": "The Solar System consists of the Sun and the objects gravitationally bound to it. It includes eight planets, dwarf planets, and various smaller bodies."},
        ],
        "gold_chunks": [0],
        "answer": "Jupiter is the largest planet in our solar system and it has 95 known moons.",
    },
    {
        "qid": "dummy_007",
        "question": "What causes tides on Earth and how often do they occur?",
        "menu": [
            {"idx": 0, "title": "Tides", "gist": "Tides are the rise and fall of sea levels.", "full_text": "Tides are the rise and fall of sea levels caused by the combined effects of the gravitational forces exerted by the Moon and the Sun. Most places experience two high tides and two low tides each day."},
            {"idx": 1, "title": "Moon", "gist": "The Moon is Earth's only natural satellite.", "full_text": "The Moon is Earth's only natural satellite. Its gravitational influence is the primary driver of Earth's ocean tides. The Moon orbits Earth at an average distance of 384,400 km."},
            {"idx": 2, "title": "Earthquakes", "gist": "An earthquake is the shaking of the Earth's surface.", "full_text": "An earthquake is the shaking of the surface of the Earth resulting from a sudden release of energy in the Earth's lithosphere that creates seismic waves."},
            {"idx": 3, "title": "Ocean currents", "gist": "Ocean currents are continuous directed movements of seawater.", "full_text": "Ocean currents are continuous, directed movements of seawater generated by forces acting upon the water, including wind, temperature differences, and salinity."},
        ],
        "gold_chunks": [0, 1],
        "answer": "Tides are caused by the gravitational forces of the Moon and the Sun. They occur approximately twice daily.",
    },
    {
        "qid": "dummy_008",
        "question": "Who painted the Mona Lisa and where is it displayed?",
        "menu": [
            {"idx": 0, "title": "Mona Lisa", "gist": "The Mona Lisa is a half-length portrait painting.", "full_text": "The Mona Lisa is a half-length portrait painting by the Italian Renaissance artist Leonardo da Vinci. It has been on permanent display at the Louvre Museum in Paris since 1797."},
            {"idx": 1, "title": "Leonardo da Vinci", "gist": "Leonardo da Vinci was an Italian polymath.", "full_text": "Leonardo da Vinci was an Italian polymath of the High Renaissance who is widely considered one of the most diversely talented individuals ever to have lived."},
            {"idx": 2, "title": "The Starry Night", "gist": "The Starry Night is an oil painting by Vincent van Gogh.", "full_text": "The Starry Night is an oil on canvas painting by the Dutch Post-Impressionist painter Vincent van Gogh. It is in the permanent collection of the Museum of Modern Art in New York City."},
            {"idx": 3, "title": "Louvre Museum", "gist": "The Louvre is the world's most-visited museum.", "full_text": "The Louvre is the world's most-visited museum and a historic landmark in Paris. It houses approximately 380,000 objects and displays 35,000 works of art."},
        ],
        "gold_chunks": [0],
        "answer": "The Mona Lisa was painted by Leonardo da Vinci and is displayed at the Louvre Museum in Paris.",
    },
    {
        "qid": "dummy_009",
        "question": "What is DNA and what is its shape called?",
        "menu": [
            {"idx": 0, "title": "DNA", "gist": "DNA is a molecule that carries genetic instructions.", "full_text": "DNA (deoxyribonucleic acid) is a molecule that carries the genetic instructions for the development, functioning, growth, and reproduction of all known organisms. Its structure is a double helix."},
            {"idx": 1, "title": "RNA", "gist": "RNA is a polymeric molecule essential in biological roles.", "full_text": "Ribonucleic acid (RNA) is a polymeric molecule essential in various biological roles in coding, decoding, regulation, and expression of genes."},
            {"idx": 2, "title": "Watson and Crick", "gist": "Watson and Crick proposed the double helix structure.", "full_text": "James Watson and Francis Crick proposed the double helix structure of DNA in 1953, building on X-ray diffraction data from Rosalind Franklin."},
            {"idx": 3, "title": "Genetics", "gist": "Genetics is a branch of biology concerned with heredity.", "full_text": "Genetics is a branch of biology concerned with the study of genes, genetic variation, and heredity in organisms."},
        ],
        "gold_chunks": [0, 2],
        "answer": "DNA is a molecule carrying genetic instructions. Its shape is called a double helix.",
    },
    {
        "qid": "dummy_010",
        "question": "What is the speed of light and who described its relationship with energy?",
        "menu": [
            {"idx": 0, "title": "Speed of light", "gist": "The speed of light in vacuum is approximately 299,792 km/s.", "full_text": "The speed of light in vacuum, commonly denoted c, is approximately 299,792,458 metres per second. It is a universal physical constant important in many areas of physics."},
            {"idx": 1, "title": "Albert Einstein", "gist": "Albert Einstein was a German-born theoretical physicist.", "full_text": "Albert Einstein was a German-born theoretical physicist who developed the theory of relativity. His mass-energy equivalence formula E=mc^2 describes the relationship between energy and the speed of light."},
            {"idx": 2, "title": "Isaac Newton", "gist": "Isaac Newton was an English mathematician.", "full_text": "Sir Isaac Newton was an English mathematician, physicist, and astronomer who is widely recognised as one of the greatest scientists of all time."},
            {"idx": 3, "title": "Quantum mechanics", "gist": "Quantum mechanics is a fundamental theory in physics.", "full_text": "Quantum mechanics is a fundamental theory in physics that provides a description of the physical properties of nature at the scale of atoms and subatomic particles."},
        ],
        "gold_chunks": [0, 1],
        "answer": "The speed of light is approximately 299,792 km/s. Albert Einstein described its relationship with energy in E=mc^2.",
    },
]


def build_dummy_dataset() -> list:
    """
    Build the dummy dataset with oracle traces generated from the raw data.

    Returns a list of trace dicts ready for conversion to chat format.
    """
    traces = []
    for item in DUMMY_ORACLE_TRACES:
        trace_text = format_oracle_trace(
            menu=item["menu"],
            gold_chunk_indices=item["gold_chunks"],
            answer=item["answer"],
        )
        traces.append({
            "qid": item["qid"],
            "question": item["question"],
            "menu": item["menu"],
            "gold_chunks": item["gold_chunks"],
            "answer": item["answer"],
            "trace": trace_text,
        })
    return traces


def build_chat_dataset() -> list:
    """
    Build dataset in chat message format ready for tokenization.

    Returns list of {"messages": [{"role":..., "content":...}, ...]} dicts.
    This is the format expected by Unsloth/TRL's SFTTrainer.
    """
    traces = build_dummy_dataset()
    return [{"messages": trace_to_chat_messages(t)} for t in traces]


# ============================================================================
# CLI: preview the dataset
# ============================================================================

if __name__ == "__main__":
    dataset = build_chat_dataset()
    print(f"Dataset size: {len(dataset)} examples\n")

    # Show first example
    example = dataset[0]
    for msg in example["messages"]:
        print(f"=== {msg['role'].upper()} ===")
        print(msg["content"])
        print()
