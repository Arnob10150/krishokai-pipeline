import type { Metadata } from "next";

import { AppProviders } from "@/components/providers/app-providers";

import "./globals.css";

export const metadata: Metadata = {
  title: "KrishokAI",
  description:
    "উপভাষাভিত্তিক কৃষি সহকারী, প্রমাণভিত্তিক রিট্রিভাল, আর কৃষকের জন্য সরাসরি ওয়েব অভিজ্ঞতা।",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="bn"
      className="h-full scroll-smooth antialiased"
    >
      <body className="min-h-full flex flex-col">
        <AppProviders>{children}</AppProviders>
      </body>
    </html>
  );
}
