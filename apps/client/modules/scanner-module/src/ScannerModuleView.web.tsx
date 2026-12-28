import * as React from 'react';
import { useEffect, useRef } from 'react';

import { ScannerModuleViewProps } from './ScannerModule.types';
import jsQR from 'jsqr';

export default function ScannerModuleView(props: ScannerModuleViewProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const animationRef = useRef<number>(0);
  const generationRef = useRef(0);

  const stopScanning = () => {
    generationRef.current += 1;
    if (animationRef.current) {
      cancelAnimationFrame(animationRef.current);
      animationRef.current = 0;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
  };

  const startScanning = async () => {
    const generation = generationRef.current + 1;
    generationRef.current = generation;

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } }
      });

      if (generation !== generationRef.current) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }

      const video = videoRef.current;
      if (!video) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }

      streamRef.current = stream;
      video.srcObject = stream;
      await video.play();

      if (generation === generationRef.current) {
        scanFrame();
      }
    } catch (error: unknown) {
      if (generation === generationRef.current) {
        const message = error instanceof Error ? error.message : String(error);
        props.onError?.({ nativeEvent: { message } });
        stopScanning();
      }
    }
  };

  const scanFrame = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.readyState !== video.HAVE_ENOUGH_DATA) {
      animationRef.current = requestAnimationFrame(scanFrame);
      return;
    }

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const code = jsQR(imageData.data, canvas.width, canvas.height);

    if (code) {
      stopScanning();
      props.onScanSuccess?.({ nativeEvent: { data: code.data } });
      return;
    }

    animationRef.current = requestAnimationFrame(scanFrame);
  };

  useEffect(() => {
    if (props.isScanning) {
      startScanning();
    } else {
      stopScanning();
    }
    return stopScanning;
  }, [props.isScanning]);

  return (
    <div style={{ width: '100%', height: '100%', position: 'relative', background: '#000' }}>
      <video
        ref={videoRef}
        style={{ width: '100%', height: '100%', objectFit: 'cover' }}
        playsInline
        muted
      />
      <canvas ref={canvasRef} style={{ display: 'none' }} />
    </div>
  );
}