package expo.modules.scannermodule

import android.Manifest
import expo.modules.interfaces.permissions.Permissions
import expo.modules.kotlin.Promise
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition

class ScannerModule : Module() {
  override fun definition() = ModuleDefinition {
    Name("ScannerModule")

    Events("onScanSuccess", "onError")

    AsyncFunction("requestCameraPermissionAsync") { promise: Promise ->
      val permissionPromise = object : Promise {
        override fun resolve(value: Any?) {
          val granted = (value as? Map<*, *>)?.get("granted") as? Boolean ?: false
          promise.resolve(granted)
        }

        override fun reject(code: String?, message: String?, cause: Throwable?) {
          promise.reject(code, message, cause)
        }
      }
      Permissions.askForPermissionsWithPermissionsManager(appContext.permissions, permissionPromise, Manifest.permission.CAMERA)
    }

    View(ScannerModuleView::class) {
      Prop("isScanning") { view: ScannerModuleView, scanning: Boolean ->
        view.setIsScanning(scanning)
      }
      Events("onScanSuccess", "onError")
    }
  }
}
