package expo.modules.scannermodule

import android.Manifest
import android.os.Bundle
import expo.modules.interfaces.permissions.Permissions
import expo.modules.interfaces.permissions.PermissionsResponse
import expo.modules.kotlin.Promise
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition

class ScannerModule : Module() {
  private fun requestCameraPermission(promise: Promise) {
    val permissionPromise = object : Promise {
      override fun resolve(value: Any?) {
        val granted = (value as? Bundle)?.getBoolean(PermissionsResponse.GRANTED_KEY) ?: false
        promise.resolve(granted)
      }

      override fun reject(code: String?, message: String?, cause: Throwable?) {
        promise.reject(code, message, cause)
      }
    }
    Permissions.askForPermissionsWithPermissionsManager(appContext.permissions, permissionPromise, Manifest.permission.CAMERA)
  }

  override fun definition() = ModuleDefinition {
    Name("ScannerModule")
    Events("onScanSuccess", "onError")
    AsyncFunction("requestCameraPermissionAsync") { promise: Promise -> requestCameraPermission(promise) }
    View(ScannerModuleView::class) {
      Prop("isScanning") { view: ScannerModuleView, scanning: Boolean ->
        view.setIsScanning(scanning)
      }
      Events("onScanSuccess", "onError")
    }
  }
}
