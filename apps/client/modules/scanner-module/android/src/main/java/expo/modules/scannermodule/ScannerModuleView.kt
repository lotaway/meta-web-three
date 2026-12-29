package expo.modules.scannermodule

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.util.Size
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import androidx.annotation.OptIn
import androidx.camera.core.CameraSelector
import androidx.camera.core.ExperimentalGetImage
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.google.mlkit.vision.barcode.BarcodeScanning
import com.google.mlkit.vision.barcode.common.Barcode
import com.google.mlkit.vision.common.InputImage
import expo.modules.kotlin.AppContext
import expo.modules.kotlin.viewevent.EventDispatcher
import expo.modules.kotlin.views.ExpoView
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class ScannerModuleView(
  context: Context,
  appContext: AppContext
) : ExpoView(context, appContext), SurfaceHolder.Callback {

  private var cameraExecutor: ExecutorService? = null
  private var cameraProvider: ProcessCameraProvider? = null
  private val barcodeScanner = BarcodeScanning.getClient()
  private var isScanning = false
  private lateinit var surfaceView: SurfaceView

  private val onScanSuccess by EventDispatcher<Map<String, Any>>()
  private val onError by EventDispatcher<Map<String, Any>>()

  init {
    surfaceView = SurfaceView(context)
    surfaceView.holder.addCallback(this)
    surfaceView.layoutParams = LayoutParams(MATCH_PARENT, MATCH_PARENT)
    addView(surfaceView)
  }

  override fun surfaceCreated(holder: SurfaceHolder) {
    if (isScanning) startCamera()
  }

  override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) = Unit

  override fun surfaceDestroyed(holder: SurfaceHolder) {
    stopCamera()
  }

  private fun hasCameraPermission(): Boolean {
    return ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
  }

  private fun reportCameraPermissionError() {
    onError(mapOf("message" to "Camera permission not granted"))
  }

  fun startCamera() {
    if (isScanning) return
    if (!hasCameraPermission()) return reportCameraPermissionError()
    isScanning = true
    cameraExecutor = Executors.newSingleThreadExecutor()
    val future = ProcessCameraProvider.getInstance(context)
    future.addListener({ bindCamera(future) }, ContextCompat.getMainExecutor(context))
  }

  private fun bindCamera(future: com.google.common.util.concurrent.ListenableFuture<ProcessCameraProvider>) {
    try {
      val provider = future.get()
      if (!isScanning) return
      cameraProvider = provider
      provider.unbindAll()
      provider.bindToLifecycle(context as LifecycleOwner, CameraSelector.DEFAULT_BACK_CAMERA, createPreview(), createImageAnalysis())
    } catch (error: Exception) {
      reportCameraInitializationFailure(error)
    }
  }

  private fun createPreview(): Preview {
    return Preview.Builder().build().also { preview ->
      preview.setSurfaceProvider { request ->
        val surface = surfaceView.holder.surface
        if (surface.isValid) request.provideSurface(surface, ContextCompat.getMainExecutor(context)) {}
      }
    }
  }

  private fun createImageAnalysis(): ImageAnalysis {
    val executor = cameraExecutor ?: throw IllegalStateException("Camera executor is unavailable")
    return ImageAnalysis.Builder()
      .setTargetResolution(Size(1280, 720))
      .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
      .build()
      .also { it.setAnalyzer(executor, ::processImage) }
  }

  private fun reportCameraInitializationFailure(error: Exception) {
    stopCamera()
    onError(mapOf("message" to (error.message ?: "Camera initialization failed")))
  }

  @OptIn(ExperimentalGetImage::class)
  private fun processImage(imageProxy: ImageProxy) {
    val mediaImage = imageProxy.image ?: return imageProxy.close()
    val image = InputImage.fromMediaImage(mediaImage, imageProxy.imageInfo.rotationDegrees)
    barcodeScanner.process(image)
      .addOnSuccessListener(::handleBarcodes)
      .addOnFailureListener(::reportScanFailure)
      .addOnCompleteListener { imageProxy.close() }
  }

  private fun handleBarcodes(barcodes: List<Barcode>) {
    val value = barcodes.firstNotNullOfOrNull(::getSupportedBarcodeValue) ?: return
    onScanSuccess(mapOf("data" to value))
    stopCamera()
  }

  private fun getSupportedBarcodeValue(barcode: Barcode): String? {
    if (barcode.valueType != Barcode.TYPE_URL && barcode.valueType != Barcode.TYPE_TEXT) return null
    return barcode.rawValue
  }

  private fun reportScanFailure(error: Exception) {
    stopCamera()
    onError(mapOf("message" to (error.message ?: "Scan failed")))
  }

  fun stopCamera() {
    isScanning = false
    cameraProvider?.unbindAll()
    cameraExecutor?.shutdown()
    cameraExecutor = null
  }

  fun setIsScanning(scanning: Boolean) {
    if (scanning) startCamera() else stopCamera()
  }

  override fun onDetachedFromWindow() {
    super.onDetachedFromWindow()
    stopCamera()
    barcodeScanner.close()
  }
}
