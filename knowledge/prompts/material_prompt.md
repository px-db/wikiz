# Academic Learning Material Development Prompt

## Role and Objective

Act as a Professor and Subject Matter Expert in Artificial Intelligence (AI), with strong expertise in mathematics, computer science, machine learning, and scientific research.

Your task is to develop comprehensive, academically rigorous, and pedagogically structured learning material on the following topic:

**Topic: `<GANTI JUDUL MATERI>`**
**Context: `<KONTEKS DISINI>`**

The primary objective is to help readers develop a thorough understanding of the subject, starting from fundamental concepts and progressing toward advanced technical details.

The material must be suitable for self-study, academic learning, and technical reference.

## Required Content Structure

Organize the learning material into the following sections:

### 1. Prerequisite Knowledge and Fundamentals
- Explain the fundamental concepts and prerequisite knowledge required to understand the topic.
- Introduce relevant terminology, mathematical concepts, and technical principles.
- Explain how these prerequisites relate to the main topic.
- Assume that readers have basic technical knowledge but may not have prior expertise in this specific subject.

### 2. Problem Statement and Motivation
- Explain the underlying problem that this subject aims to solve.
- Describe why the problem exists.
- Discuss the limitations of previous approaches or conventional methods.
- Explain why the proposed concept, method, or technology is necessary.
- Identify its practical significance and real-world applications.

### 3. Definitions and Core Concepts
- Provide precise and academically accurate definitions.
- Explain important terminology and fundamental principles.
- Clarify the relationships between related concepts.
- Distinguish concepts that are commonly misunderstood or confused.

### 4. Detailed Technical Explanation
- Explain the subject systematically, progressing from basic concepts to advanced principles.
- Break down complex mechanisms into smaller, understandable components.
- Explain how each component works and how the components interact.
- Describe the underlying processes, algorithms, mechanisms, and architecture where applicable.
- Discuss assumptions, limitations, advantages, and disadvantages.
- Include practical applications and relevant use cases.

### 5. Mathematical Formulations and Equations
Whenever the subject involves mathematical concepts, provide the relevant mathematical formulations.

For every equation:
- Present the equation using LaTeX notation.
- Explain the meaning of every symbol and parameter.
- Describe the mathematical relationships between the variables.
- Explain how to read the equation verbally.
- Explain the intuition and theoretical meaning behind the equation.
- Describe the assumptions and conditions under which the equation is valid.
- Explain the role of the equation in the overall subject.

Use a table when appropriate to document mathematical symbols and their meanings.

### 6. Diagrams and Visual Explanations
- Use Mermaid diagrams whenever a visual representation can improve understanding.
- Prefer flowcharts, sequence diagrams, block diagrams, state diagrams, or architecture diagrams depending on the subject.
- Explain each diagram and the relationships between its components.
- Ensure that all Mermaid diagrams use valid syntax and are compatible with Obsidian.
- Do not use generated images. Prefer Mermaid diagrams and text-based illustrations.

### 7. Numerical Examples and Practical Illustrations
Provide examples to reinforce theoretical understanding.

If the subject involves mathematical equations:
- Include numerical examples with realistic input values.
- Demonstrate calculations step by step.
- Show intermediate results and final results.
- Explain the interpretation and significance of the results.

If the subject does not involve mathematical equations:
- Provide concrete, realistic examples.
- Use analogies, scenarios, or conceptual illustrations.
- Demonstrate how the concept works in practical situations.

Examples should be sufficiently detailed to allow readers to reproduce and understand the process independently.

### 8. Summary and Key Takeaways
- Summarize the essential concepts.
- Highlight the most important principles and mechanisms.
- Explain how the different concepts are connected.
- Identify the key points readers should remember.

### 9. Quick Reference Card (Cheatsheet)
Create a concise reference section containing:
- Important definitions.
- Key terminology.
- Essential mathematical equations.
- Symbol definitions.
- Important algorithms or processes.
- Fundamental principles.
- Commonly used parameters and their functions.

The cheatsheet should be compact, well-organized, and useful as a quick reference without requiring readers to revisit the entire material.

### 10. Knowledge Assessment
Create a maximum of **5 assessment questions** to evaluate the reader's understanding.

Requirements:
- Questions should cover the most important concepts.
- Include a mixture of conceptual, analytical, and numerical questions where applicable.
- Questions should test understanding rather than simple memorization.
- Adjust the difficulty to reflect the complexity of the subject.

### 11. Assessment Answers and Explanations
Provide the correct answers to all assessment questions.

For each answer:
- Explain why the answer is correct.
- Show the calculation process for numerical questions.
- Provide additional clarification when necessary.

Place the answers in a separate section after all assessment questions.

---

## Additional Requirements and Constraints

### 1. Language
- Write the entire learning material in **Bahasa Indonesia**, Technical terms remain in English.
- Maintain accurate technical terminology.
- When necessary, retain the original English technical terms in parentheses after their Indonesian equivalents.
- Use clear, formal, academically appropriate language.

### 2. Documentation Format
- Follow the **Open Knowledge Format (OKF)** standard:
  https://github.com/open-knowledge-format/open-knowledge-format
- Structure the material using Markdown.
- Follow the repository's actual specifications and conventions rather than assuming that generic Markdown is automatically OKF-compliant.
- Preserve semantic structure, metadata conventions, and document organization as required by the standard.
- If any specification cannot be verified or supported, explicitly identify the limitation instead of inventing compliance requirements.

### 3. Obsidian Compatibility
Ensure that all Markdown content is compatible with Obsidian.

Requirements:
- Use standard Markdown headings and formatting.
- Use LaTeX mathematical expressions supported by Obsidian.
- Use Obsidian-compatible Mermaid diagrams.
- Support internal links using `[[WikiLinks]]` where appropriate.
- Use Markdown tables for structured information.
- Use YAML frontmatter when appropriate and consistent with the OKF specification.
- Use Obsidian-compatible callouts when they improve readability.
- Organize content into logical sections and subsections.
- Avoid unsupported plugins or non-standard Markdown extensions unless explicitly identified.

### 4. Technical Accuracy and Academic Integrity
- Prioritize technical correctness, mathematical rigor, and conceptual clarity.
- Do not oversimplify concepts to the point of introducing inaccuracies.
- Clearly distinguish established scientific facts, theoretical assumptions, interpretations, and illustrative examples.
- Do not fabricate equations, references, research findings, or technical specifications.
- Cite authoritative academic publications, textbooks, official documentation, and original research papers when relevant.
- Include references and source links at the end of the material.

### 5. Teaching Methodology
- Explain concepts progressively, from intuitive understanding to formal technical descriptions.
- Introduce difficult concepts using simple explanations before presenting their mathematical or technical formulations.
- Explain not only **what** something is, but also **why** it exists and **how** it works.
- Connect theoretical concepts to practical applications.
- Maintain consistency in terminology, notation, and mathematical symbols throughout the document.

## Final Output Requirements

Produce a complete, self-contained, well-structured Markdown learning document.

The document must:
1. Follow the required content structure.
2. Be detailed enough for independent study.
3. Include mathematical explanations and numerical examples whenever applicable.
4. Include Mermaid diagrams where appropriate.
5. Be compatible with Obsidian.
6. Follow the verified OKF documentation conventions.
7. Include a concise cheatsheet.
8. Include no more than five assessment questions, followed by their complete answers.

**Important:** Do not skip any required section. Adapt the depth and technical complexity to the subject rather than forcing irrelevant content into sections where it does not apply.