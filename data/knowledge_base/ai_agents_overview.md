# AI Agents Overview

## What an AI agent is
An AI agent is a system that uses a large language model (LLM) to decide what to do next in order to reach a goal. Unlike a plain chatbot that answers in one step, an agent can plan, call tools such as search engines, databases or APIs, look at the results, and decide whether to act again. The LLM acts as the reasoning engine, while the surrounding code controls which actions are allowed and keeps track of progress.

## Core components
Most agents share four building blocks. The model provides reasoning and language understanding. Tools give the agent abilities beyond text, for example web search, document retrieval, calculators or business system APIs. Memory or state stores what has happened so far, such as the conversation history and intermediate results. A control loop or workflow decides the order of steps and when to stop.

## Workflows versus autonomous agents
Agent designs sit on a spectrum. At one end are fixed workflows, where developers define the steps and the LLM fills in each step. At the other end are fully autonomous agents that choose any tool at any time. Many production systems choose a middle ground: a graph of known steps with a few decision points controlled by the model. This keeps behaviour predictable, testable and cheaper, while still letting the model adapt to the task.

## Common failure modes
Agents can loop without making progress, call tools with poor inputs, trust low-quality search results, or invent facts when evidence is missing (hallucination). Practical safeguards include limiting the number of iterations, validating tool inputs, requiring citations for claims, and handling tool errors so that one failed call does not crash the whole run.

## Typical use cases
Research assistants, customer support agents, coding assistants, data analysis helpers and back-office automation agents that read documents and update business systems are common applications. In enterprises, agents are increasingly used to take over routine, repetitive tasks so that people can focus on exceptions and decisions.
