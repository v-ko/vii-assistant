// Shared transcript wrapper over @misli/chat-ui's ChatThread.
import {
  type ChatImagePart,
  type ChatMessage,
  ChatThread,
  type ImageUrlResolver,
} from "@misli/chat-ui";
import "@misli/chat-ui/styles.css";
import type { ReactNode } from "react";

export interface ChatTranscriptProps {
  messages: readonly ChatMessage[];
  isRunning: boolean;
  compact?: boolean;
  showComposer?: boolean;
  canPrompt?: boolean;
  canCancel?: boolean;
  composerPlaceholder?: string;
  emptyText?: string;
  beforeComposer?: ReactNode;
  resolveImageUrl?: ImageUrlResolver;
  onImageClick?: (resolvedSrc: string, part: ChatImagePart) => void;
  onSend?: (text: string) => Promise<void> | void;
  onCancel?: () => Promise<void> | void;
}

export function ChatTranscript({
  messages,
  isRunning,
  compact = false,
  showComposer = false,
  canPrompt = true,
  canCancel = true,
  composerPlaceholder,
  emptyText = "No messages yet.",
  beforeComposer,
  resolveImageUrl,
  onImageClick,
  onSend,
  onCancel,
}: ChatTranscriptProps) {
  return (
    <ChatThread
      messages={messages}
      theme="dark"
      compact={compact}
      autoScroll={true}
      isRunning={isRunning}
      showComposer={showComposer}
      canPrompt={canPrompt}
      canCancel={canCancel}
      composerPlaceholder={composerPlaceholder}
      emptyText={emptyText}
      beforeComposer={beforeComposer}
      resolveImageUrl={resolveImageUrl}
      onImageClick={onImageClick}
      onSend={onSend}
      onCancel={onCancel}
    />
  );
}
