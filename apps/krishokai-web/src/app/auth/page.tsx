import { Suspense } from "react";
import Link from "next/link";
import { redirect } from "next/navigation";

import { AuthCard } from "@/components/auth/auth-card";
import { LogoMark } from "@/components/common/logo-mark";
import { Button } from "@/components/ui/button";
import { getCurrentUser } from "@/lib/auth";

export default async function AuthPage() {
  const user = await getCurrentUser();

  if (user) {
    redirect("/chat");
  }

  return (
    <main className="page-shell">
      <section className="mx-auto flex min-h-screen w-full max-w-6xl items-center px-4 py-8 sm:px-6 lg:px-8">
        <div className="grid w-full gap-6 lg:grid-cols-[minmax(0,0.9fr)_minmax(380px,0.7fr)]">
          <div className="glass-panel flex flex-col justify-between rounded-[2rem] p-6 sm:p-8">
            <div className="space-y-6">
              <LogoMark />
              <div className="space-y-4">
                <p className="text-sm font-semibold uppercase tracking-[0.22em] text-emerald-900/55">
                  নিরাপদ প্রবেশদ্বার
                </p>
                <h1 className="font-[family-name:var(--font-display)] text-4xl font-semibold leading-tight text-emerald-950 sm:text-5xl">
                  লগইন, নিবন্ধন, আর তারপর সাত উপভাষার কৃষক চ্যাট।
                </h1>
                <p className="max-w-xl text-base leading-8 text-emerald-950/74">
                  এখানে ব্যবহারকারী প্রথমে নিরাপদভাবে প্রবেশ করবে, তারপর নিজের
                  পছন্দের উপভাষা বেছে নিয়ে সরাসরি কৃষি সহকারীর সাথে কথা বলবে।
                </p>
              </div>
            </div>

            <div className="mt-8 flex flex-wrap gap-3">
              <Button asChild size="lg" className="rounded-full px-5">
                <Link href="/chat">ডেমো কর্মক্ষেত্র খুলুন</Link>
              </Button>
              <Button
                asChild
                variant="outline"
                size="lg"
                className="rounded-full border-emerald-200 bg-white/70 px-5 text-emerald-950 hover:bg-white"
              >
                <Link href="/">হোমে ফিরুন</Link>
              </Button>
            </div>
          </div>

          <Suspense
            fallback={
              <div className="mesh-card rounded-[2rem] border border-white/70 bg-white/85 p-6 text-sm text-emerald-950/70">
                লগইন ঘর তইয়ার হইতাছে...
              </div>
            }
          >
            <AuthCard />
          </Suspense>
        </div>
      </section>
    </main>
  );
}
