import * as React from 'react';
import { useEffect, useMemo, useRef } from 'react';

import { ScannerModuleViewProps } from './ScannerModule.types';
import jsQR from 'jsqr';

type ScannerRefs = {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  streamRef: React.MutableRefObject<MediaStream | null>;
  animationRef: React.MutableRefObject<number>;
  generationRef: React.MutableRefObject<number>;
};

export default function ScannerModuleView(props: ScannerModuleViewProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const animationRef = useRef<number>(0);
  const generationRef = useRef(0);
  const refs = useMemo<ScannerRefs>(() => ({ videoRef, canvasRef, streamRef, animationRef, generationRef }), []);
  useEffect(() => {
    if (props.isScanning) void startScanning(refs, props.onError, props.onScanSuccess);
    else stopScanning(refs);
    return () => stopScanning(refs);
  }, [props.isScanning]);
  return (
    <div style={{ width: '100%', height: '100%', position: 'relative', background: '#000' }}>
      <video ref={videoRef} style={{ width: '100%', height: '100%', objectFit: 'cover' }} playsInline muted />
      <canvas ref={canvasRef} style={{ display: 'none' }} />
    </div>
  );
}

function stopStream(stream: MediaStream) {
  stream.getTracks().forEach(track => track.stop());
}

function stopScanning(refs: ScannerRefs) {
  refs.generationRef.current += 1;
  if (refs.animationRef.current) {
    cancelAnimationFrame(refs.animationRef.current);
    refs.animationRef.current = 0;
  }
  if (refs.streamRef.current) {
    stopStream(refs.streamRef.current);
    refs.streamRef.current = null;
  }
}

function reportScanningError(refs: ScannerRefs, error: unknown, onError?: ScannerModuleViewProps['onError']) {
  const message = error instanceof Error ? error.message : String(error);
  onError?.({ nativeEvent: { message } });
  stopScanning(refs);
}

async function prepareVideoStream(refs: ScannerRefs, generation: number): Promise<boolean> {
  const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } } });
  if (generation !== refs.generationRef.current) {
    stopStream(stream);
    return false;
  }
  const video = refs.videoRef.current;
  if (!video) {
    stopStream(stream);
    return false;
  }
  refs.streamRef.current = stream;
  video.srcObject = stream;
  await video.play();
  return generation === refs.generationRef.current;
}

async function startScanning(refs: ScannerRefs, onError?: ScannerModuleViewProps['onError'], onScanSuccess?: ScannerModuleViewProps['onScanSuccess']) {
  const generation = refs.generationRef.current + 1;
  refs.generationRef.current = generation;
  try {
    if (await prepareVideoStream(refs, generation)) scanFrame(refs, onScanSuccess);
  } catch (error: unknown) {
    if (generation === refs.generationRef.current) reportScanningError(refs, error, onError);
  }
}

function decodeFrame(video: HTMLVideoElement, canvas: HTMLCanvasElement): string | null {
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  return jsQR(imageData.data, canvas.width, canvas.height)?.data ?? null;
}

function scanFrame(refs: ScannerRefs, onScanSuccess?: ScannerModuleViewProps['onScanSuccess']) {
  const video = refs.videoRef.current;
  const canvas = refs.canvasRef.current;
  if (!video || !canvas || video.readyState !== video.HAVE_ENOUGH_DATA) {
    refs.animationRef.current = requestAnimationFrame(() => scanFrame(refs, onScanSuccess));
    return;
  }
  const data = decodeFrame(video, canvas);
  if (data) {
    stopScanning(refs);
    onScanSuccess?.({ nativeEvent: { data } });
    return;
  }
  refs.animationRef.current = requestAnimationFrame(() => scanFrame(refs, onScanSuccess));
}
