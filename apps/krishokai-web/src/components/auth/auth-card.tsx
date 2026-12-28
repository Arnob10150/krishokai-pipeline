"use client";

import { useActionState } from "react";
import { useSearchParams } from "next/navigation";

import {
  type AuthActionState,
  signInAction,
  signUpAction,
} from "@/app/actions/auth";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { hasSupabaseEnv } from "@/lib/env";

const initialState: AuthActionState = {};

function AuthForm({
  title,
  description,
  action,
  submitLabel,
}: {
  title: string;
  description: string;
  action: (
    state: AuthActionState,
    formData: FormData,
  ) => Promise<AuthActionState>;
  submitLabel: string;
}) {
  const [state, formAction, pending] = useActionState(action, initialState);

  return (
    <form action={formAction} className="grid gap-4">
      <div className="space-y-1">
        <h3 className="font-medium text-emerald-950">{title}</h3>
        <p className="text-sm text-emerald-950/60">{description}</p>
      </div>

      <label className="grid gap-2 text-sm text-emerald-950/78">
        ইমেইল
        <Input
          name="email"
          type="email"
          placeholder="farmer@krishok.ai"
          required
          className="h-11 rounded-2xl border-emerald-200 bg-white/90"
        />
      </label>

      <label className="grid gap-2 text-sm text-emerald-950/78">
        পাসওয়ার্ড
        <Input
          name="password"
          type="password"
          placeholder="কমপক্ষে ৬ অক্ষর"
          required
          className="h-11 rounded-2xl border-emerald-200 bg-white/90"
        />
      </label>

      {state.error ? (
        <p className="rounded-2xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
          {state.error}
        </p>
      ) : null}

      {state.success ? (
        <p className="rounded-2xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-700">
          {state.success}
        </p>
      ) : null}

      <Button type="submit" size="lg" className="h-11 rounded-2xl" disabled={pending}>
        {pending ? "চলছে..." : submitLabel}
      </Button>
    </form>
  );
}

export function AuthCard() {
  const supabaseReady = hasSupabaseEnv();
  const searchParams = useSearchParams();
  const activeTab = searchParams.get("tab") === "sign-up" ? "sign-up" : "sign-in";

  return (
    <Card className="mesh-card border border-white/70 bg-white/85">
      <CardHeader className="space-y-2">
        <CardTitle>লগইন ও নিবন্ধন</CardTitle>
        <CardDescription>
          Supabase যুক্ত থাকলে এই ফর্ম থেকেই নিরাপদভাবে প্রবেশ করা যাবে। না থাকলে
          ডেমো মোডে চ্যাট দেখা যাবে।
        </CardDescription>
      </CardHeader>
      <CardContent className="grid gap-5">
        {!supabaseReady ? (
          <div className="rounded-[1.5rem] border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800">
            এই পরিবেশে Supabase ভ্যারিয়েবল এখনো সেট করা হয়নি। তাই বাস্তব লগইন এখনো
            সক্রিয় নয়, তবে ডেমো চ্যাট চালানো যাবে।
          </div>
        ) : null}

        <Tabs defaultValue={activeTab} className="gap-4">
          <TabsList className="grid w-full grid-cols-2 rounded-2xl bg-emerald-100/80">
            <TabsTrigger value="sign-in">লগইন</TabsTrigger>
            <TabsTrigger value="sign-up">নিবন্ধন</TabsTrigger>
          </TabsList>

          <TabsContent value="sign-in">
            <AuthForm
              title="আপনার সেশনে ফিরুন"
              description="ইমেইল ও পাসওয়ার্ড দিয়ে আপনার কৃষক সহকারী কর্মক্ষেত্রে প্রবেশ করুন।"
              action={signInAction}
              submitLabel="লগইন করুন"
            />
          </TabsContent>

          <TabsContent value="sign-up">
            <AuthForm
              title="নতুন অ্যাকাউন্ট খুলুন"
              description="কৃষক, গবেষক, বা মূল্যায়নকারী সবার জন্য নতুন নিরাপদ অ্যাকাউন্ট তৈরি করুন।"
              action={signUpAction}
              submitLabel="নিবন্ধন করুন"
            />
          </TabsContent>
        </Tabs>
      </CardContent>
    </Card>
  );
}
