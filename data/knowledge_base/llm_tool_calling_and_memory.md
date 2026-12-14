# LLM Tool Calling and Memory

## Tool calling
Tool calling, also called function calling, lets an LLM request that the application run a function. The developer describes each tool with a name, a description and the expected arguments. The model returns a structured request such as a tool name plus arguments, the application executes the function, and the result is passed back to the model. The model never runs code itself; the application stays in control and can validate or refuse any request.

## Structured output
Structured output asks the model to answer in a fixed schema, for example a Pydantic model or JSON schema. This is useful for planning steps, because the code receives typed fields such as a list of tool calls or a true/false decision instead of free text that must be parsed. Applications should still handle the case where the model output does not match the schema.

## Short-term memory
Short-term memory is the information kept within one conversation: previous messages, intermediate results and decisions. Agents often rewrite follow-up questions such as "what about its risks?" into standalone questions using this history, so that searches are specific. Long histories are usually trimmed to the most recent messages to control cost and context length.

## Long-term memory
Long-term memory persists across conversations, for example user preferences or facts learned earlier, and is usually stored in a database and retrieved when relevant. It must be designed carefully for privacy and accuracy.

## Error handling for tools
Tools fail: APIs time out, rate limits are hit, inputs are invalid, or searches return nothing. Robust agents wrap every tool call, return errors as data instead of crashing, retry with a modified query when useful, fall back to alternative providers, and tell the user honestly when information could not be found.
