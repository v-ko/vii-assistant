// Shared transcript wrapper over @misli/chat-ui's ChatThread.
import {
  type ChatImagePart,
  type ChatMessage,
  ChatThread,
  type ChatVoiceReplyPart,
  type ImageUrlResolver,
} from "@misli/chat-ui";
import "@misli/chat-ui/styles.css";
import type { ReactNode } from "react";

export interface ChatTranscriptProps {
  messages: readonly ChatMessage[];
  isRunning: boolean;
  theme?: "light" | "dark" | "inherit";
  compact?: boolean;
  showComposer?: boolean;
  canPrompt?: boolean;
  canCancel?: boolean;
  composerPlaceholder?: string;
  emptyText?: string;
  beforeComposer?: ReactNode;
  resolveImageUrl?: ImageUrlResolver;
  onImageClick?: (resolvedSrc: string, part: ChatImagePart) => void;
  activeVoiceReplyId?: string | null;
  onPlayVoiceReply?: (part: ChatVoiceReplyPart) => void;
  onStopVoiceReply?: (part: ChatVoiceReplyPart) => void;
  onSend?: (text: string) => Promise<void> | void;
  onCancel?: () => Promise<void> | void;
}

export function ChatTranscript({
  messages,
  isRunning,
  theme = "dark",
  compact = false,
  showComposer = false,
  canPrompt = true,
  canCancel = true,
  composerPlaceholder,
  emptyText = "No messages yet.",
  beforeComposer,
  resolveImageUrl,
  onImageClick,
  activeVoiceReplyId,
  onPlayVoiceReply,
  onStopVoiceReply,
  onSend,
  onCancel,
}: ChatTranscriptProps) {
  return (
    <ChatThread
      messages={messages}
      theme={theme}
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
      activeVoiceReplyId={activeVoiceReplyId}
      onPlayVoiceReply={onPlayVoiceReply}
      onStopVoiceReply={onStopVoiceReply}
      onSend={onSend}
      onCancel={onCancel}
    />
  );
}
