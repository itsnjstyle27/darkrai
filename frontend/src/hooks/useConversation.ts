import { useContext } from 'react';
import { ConversationContext, type ConversationContextValue } from '../context/conversationContextValue';

export function useConversation(): ConversationContextValue {
  const context = useContext(ConversationContext);
  if (!context) throw new Error('useConversation must be used inside ConversationProvider');
  return context;
}
