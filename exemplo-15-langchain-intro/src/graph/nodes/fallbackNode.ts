import { AIMessage, HumanMessage, SystemMessage } from "langchain";
import { type GraphState } from "../graph.ts";

export function fallbackNode(state: GraphState): GraphState {
  const message = "Unknown command. Try 'make this uppercase' or 'CONVERT TO LOWERCASE'";

  const fallbackMessage = new AIMessage(message).content.toString();
  return {
    ...state,
    /**
     * EM MENSAGENS DEVE FICAR APENAS HumanMessage  or SystemMessage
     */
    messages: [
      ...state.messages,
      //  new SystemMessage("hey there!")
    ],
    output: message,
  };
}
