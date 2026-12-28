import { ChatExperience } from "@/components/chat/chat-experience";
import { requireUser } from "@/lib/auth";
import { hasSupabaseEnv } from "@/lib/env";

export default async function ChatPage() {
  const user = await requireUser();

  return (
    <ChatExperience
      authEnabled={hasSupabaseEnv()}
      userEmail={user?.email ?? null}
    />
  );
}
