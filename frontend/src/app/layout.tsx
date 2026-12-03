import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "Survive, Somehow | Every decision has a consequence",
  description: "Step into a crisis. Make your choices. Find out whether you survive.",
  applicationName: "Survive, Somehow"
};

export const viewport: Viewport = {
  themeColor: "#0b0d0e",
  colorScheme: "dark"
};

export default function RootLayout({ children }: Readonly<{ children: ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
