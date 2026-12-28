"use server";

import { revalidatePath } from "next/cache";
import { redirect } from "next/navigation";

import { getBaseUrl, hasSupabaseEnv } from "@/lib/env";
import { createSupabaseServerClient } from "@/lib/supabase/server";

export type AuthActionState = {
  error?: string;
  success?: string;
};

function readCredentials(formData: FormData) {
  return {
    email: String(formData.get("email") || "").trim(),
    password: String(formData.get("password") || "").trim(),
  };
}

export async function signInAction(
  _prevState: AuthActionState,
  formData: FormData,
): Promise<AuthActionState> {
  if (!hasSupabaseEnv()) {
    return {
      error:
        "Supabase ভ্যারিয়েবল এখনো সেট করা হয়নি। বাস্তব লগইন চালু করতে এগুলো যোগ করুন।",
    };
  }

  const supabase = await createSupabaseServerClient();
  if (!supabase) {
    return { error: "Supabase ক্লায়েন্ট চালু করা যায়নি।" };
  }

  const { email, password } = readCredentials(formData);
  const { error } = await supabase.auth.signInWithPassword({ email, password });

  if (error) {
    return { error: "লগইন সম্পন্ন হয়নি। ইমেইল বা পাসওয়ার্ড আবার দেখুন।" };
  }

  revalidatePath("/", "layout");
  redirect("/chat");
}

export async function signUpAction(
  _prevState: AuthActionState,
  formData: FormData,
): Promise<AuthActionState> {
  if (!hasSupabaseEnv()) {
    return {
      error:
        "Supabase ভ্যারিয়েবল এখনো সেট করা হয়নি। বাস্তব নিবন্ধন চালু করতে এগুলো যোগ করুন।",
    };
  }

  const supabase = await createSupabaseServerClient();
  if (!supabase) {
    return { error: "Supabase ক্লায়েন্ট চালু করা যায়নি।" };
  }

  const { email, password } = readCredentials(formData);
  const { error } = await supabase.auth.signUp({
    email,
    password,
    options: {
      emailRedirectTo: `${getBaseUrl()}/chat`,
    },
  });

  if (error) {
    return { error: "নিবন্ধন সম্পন্ন হয়নি। তথ্যগুলো আবার যাচাই করুন।" };
  }

  return {
    success:
      "অ্যাকাউন্ট তৈরি হয়েছে। Supabase-এ ইমেইল ভেরিফিকেশন চালু থাকলে আগে ইনবক্স দেখে নিশ্চিত করুন।",
  };
}

export async function signOutAction() {
  if (hasSupabaseEnv()) {
    const supabase = await createSupabaseServerClient();
    await supabase?.auth.signOut();
  }

  revalidatePath("/", "layout");
  redirect("/");
}
