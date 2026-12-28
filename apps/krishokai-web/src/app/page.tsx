import Link from "next/link";
import {
  ArrowRight,
  Bot,
  Leaf,
  ShieldCheck,
  Sparkles,
  Workflow,
} from "lucide-react";

import { LogoMark } from "@/components/common/logo-mark";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { getCurrentUser } from "@/lib/auth";

const pillars = [
  {
    icon: Workflow,
    title: "পাঁচ ধাপের থিসিস পাইপলাইন",
    body: "উপভাষা শনাক্তকরণ, রিট্রিভাল, বাংলা পরামর্শ, উপভাষা রূপান্তর, আর ছবি-ভিত্তিক সহায়তা এক জায়গায়।",
  },
  {
    icon: Sparkles,
    title: "গবেষণা-উপযোগী ট্রেস",
    body: "প্রতিটি উত্তরের সাথে প্রমাণ, আস্থা-স্কোর, আর ব্যবহৃত মডেলপথ দৃশ্যমান থাকে।",
  },
  {
    icon: ShieldCheck,
    title: "স্থাপনযোগ্য ওয়েব পণ্য",
    body: "Next.js, Supabase-ভিত্তিক নিরাপদ প্রবেশ, আর FastAPI ব্যাকএন্ড মিলে এটিকে বাস্তব পণ্যে রূপ দিয়েছে।",
  },
];

const metrics = [
  { label: "উপভাষা নির্বাচন", value: "৭টি" },
  { label: "মূল্যায়ন বিস্তার", value: "১০০টি RAG প্রশ্ন" },
  { label: "ইন্টারফেস", value: "সবুজ কৃষক-চ্যাট" },
  { label: "গবেষণা প্যানেল", value: "প্রমাণ + মানমাত্রা" },
];

export default async function Home() {
  const user = await getCurrentUser();

  return (
    <main className="page-shell">
      <section className="mx-auto flex w-full max-w-7xl flex-col gap-8 px-4 py-6 sm:px-6 lg:px-8">
        <header className="glass-panel relative overflow-hidden rounded-[2rem] p-6 sm:p-8">
          <div className="absolute inset-y-0 right-0 hidden w-1/2 bg-[radial-gradient(circle_at_20%_30%,rgba(167,243,208,0.7),transparent_38%),radial-gradient(circle_at_80%_20%,rgba(74,222,128,0.35),transparent_34%),linear-gradient(135deg,transparent,rgba(22,163,74,0.08))] lg:block" />
          <div className="relative flex flex-col gap-8">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <LogoMark />
              <div className="flex flex-wrap items-center gap-3">
                <Badge className="rounded-full bg-emerald-900 px-3 py-1 text-white">
                  থিসিস থেকে পণ্য
                </Badge>
                <Badge
                  variant="outline"
                  className="rounded-full border-emerald-200 bg-white/70 px-3 py-1 text-emerald-900"
                >
                  প্রমাণভিত্তিক কৃষি সহকারী
                </Badge>
              </div>
            </div>

            <div className="grid gap-8 lg:grid-cols-[minmax(0,1.2fr)_minmax(320px,0.8fr)]">
              <div className="space-y-6">
                <div className="flex flex-wrap gap-2">
                  <Badge
                    variant="secondary"
                    className="rounded-full bg-white/80 px-3 py-1 text-emerald-900"
                  >
                    <Leaf className="size-3.5" />
                    কৃষকের উপভাষা নিয়ন্ত্রণ
                  </Badge>
                  <Badge
                    variant="secondary"
                    className="rounded-full bg-white/80 px-3 py-1 text-emerald-900"
                  >
                    <Bot className="size-3.5" />
                    চ্যাটধর্মী গবেষণা UI
                  </Badge>
                </div>

                <div className="space-y-4">
                  <h1 className="max-w-3xl font-[family-name:var(--font-display)] text-4xl leading-tight font-semibold text-emerald-950 sm:text-5xl lg:text-6xl">
                    KrishokAI এখন নোটবুক নয়, সাত উপভাষার বাস্তব কৃষক সহকারী।
                  </h1>
                  <p className="max-w-2xl text-base leading-8 text-emerald-950/78 sm:text-lg">
                    এখানে ব্যবহারকারী নিজের উপভাষা বেছে নিয়ে লিখতে, বলতে, ছবি দিতে,
                    আর প্রমাণসহ উত্তর দেখতে পারবে। থিসিসের মডেলগুলোও এখন সরাসরি
                    ওয়েব পণ্যের অংশ।
                  </p>
                </div>

                <div className="flex flex-wrap gap-3">
                  <Button asChild size="lg" className="rounded-full px-5">
                    <Link href="/chat">
                      চ্যাট খুলুন
                      <ArrowRight className="size-4" />
                    </Link>
                  </Button>
                  <Button
                    asChild
                    variant="outline"
                    size="lg"
                    className="rounded-full border-emerald-200 bg-white/70 px-5 text-emerald-950 hover:bg-white"
                  >
                    <Link href="/auth?tab=sign-in">
                      লগইন
                    </Link>
                  </Button>
                  <Button
                    asChild
                    variant="outline"
                    size="lg"
                    className="rounded-full border-emerald-200 bg-white/70 px-5 text-emerald-950 hover:bg-white"
                  >
                    <Link href="/auth?tab=sign-up">
                      নিবন্ধন
                    </Link>
                  </Button>
                </div>

                {user ? (
                  <p className="text-sm text-emerald-950/70">
                    বর্তমান সেশন: {user.email}
                  </p>
                ) : null}
              </div>

              <Card className="mesh-card border border-white/70 bg-white/80">
                <CardHeader>
                  <CardTitle>প্রকল্পের অবস্থান</CardTitle>
                  <CardDescription>
                    ডিপ্লয়যোগ্য, উপভাষা-নিয়ন্ত্রিত, গবেষণা-উপযোগী কৃষি সহকারী।
                  </CardDescription>
                </CardHeader>
                <CardContent className="grid gap-3">
                  {metrics.map((metric) => (
                    <div
                      key={metric.label}
                      className="rounded-2xl border border-emerald-100 bg-white/80 p-4"
                    >
                      <p className="text-sm text-emerald-900/58">{metric.label}</p>
                      <p className="mt-1 text-xl font-semibold text-emerald-950">
                        {metric.value}
                      </p>
                    </div>
                  ))}
                </CardContent>
              </Card>
            </div>
          </div>
        </header>

        <section className="story-grid">
          {pillars.map((pillar) => {
            const Icon = pillar.icon;

            return (
              <Card key={pillar.title} className="mesh-card border border-white/70 bg-white/78">
                <CardHeader>
                  <div className="flex size-12 items-center justify-center rounded-2xl bg-emerald-100 text-emerald-900 shadow-[0_14px_30px_rgba(16,185,129,0.14)]">
                    <Icon className="size-5" />
                  </div>
                  <CardTitle>{pillar.title}</CardTitle>
                </CardHeader>
                <CardContent>
                  <p className="leading-7 text-emerald-950/74">{pillar.body}</p>
                </CardContent>
              </Card>
            );
          })}
        </section>
      </section>
    </main>
  );
}
