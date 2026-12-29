import { useState, type ReactNode } from 'react';
import ScannerModule, { ScannerModuleView } from 'scanner-module';
import { Button, SafeAreaView, ScrollView, Text, View } from 'react-native';

type ScanSuccessEvent = { nativeEvent: { data: string } };
type ScannerErrorEvent = { nativeEvent: { message: string } };

type ScannerDemoProps = {
  isScanning: boolean;
  scanResult: string;
  errorMessage: string;
  onStart: () => void;
  onStop: () => void;
  onScanSuccess: (event: ScanSuccessEvent) => void;
  onError: (event: ScannerErrorEvent) => void;
};

function Group(props: { name: string; children: ReactNode }) {
  return (
    <View style={styles.group}>
      <Text style={styles.groupHeader}>{props.name}</Text>
      {props.children}
    </View>
  );
}

function ScannerViewSection({ isScanning, scanResult, errorMessage, onScanSuccess, onError }: ScannerDemoProps) {
  return (
    <Group name="Scanner">
      <ScannerModuleView isScanning={isScanning} onScanSuccess={onScanSuccess} onError={onError} style={styles.view} />
      <Text>{scanResult}</Text>
      <Text>{errorMessage}</Text>
    </Group>
  );
}

function ScannerDemoContent(props: ScannerDemoProps) {
  return (
    <ScrollView style={styles.container}>
      <Text style={styles.header}>Scanner Module Example</Text>
      <Group name="Controls">
        <Button title="Start scanning" onPress={props.onStart} disabled={props.isScanning} />
        <Button title="Stop scanning" onPress={props.onStop} disabled={!props.isScanning} />
      </Group>
      <ScannerViewSection {...props} />
    </ScrollView>
  );
}

type ScannerState = ReturnType<typeof useScannerState>

function useScannerState() {
  const [isScanning, setIsScanning] = useState(false);
  const [scanResult, setScanResult] = useState('');
  const [errorMessage, setErrorMessage] = useState('');
  return { isScanning, setIsScanning, scanResult, setScanResult, errorMessage, setErrorMessage };
}

async function startScanner(state: ScannerState) {
  state.setErrorMessage('');
  try {
    const granted = await ScannerModule.requestCameraPermissionAsync();
    if (!granted) return state.setErrorMessage('Camera permission not granted');
    state.setIsScanning(true);
  } catch (error) {
    state.setErrorMessage(error instanceof Error ? error.message : 'Camera permission request failed');
  }
}

function handleScanSuccess(state: ScannerState, event: ScanSuccessEvent) {
  state.setScanResult(event.nativeEvent.data);
  state.setIsScanning(false);
}

function handleScanError(state: ScannerState, event: ScannerErrorEvent) {
  state.setErrorMessage(event.nativeEvent.message);
  state.setIsScanning(false);
}

function useScannerActions(state: ScannerState) {
  return {
    onStart: () => startScanner(state),
    onStop: () => state.setIsScanning(false),
    onScanSuccess: (event: ScanSuccessEvent) => handleScanSuccess(state, event),
    onError: (event: ScannerErrorEvent) => handleScanError(state, event),
  };
}

function useScannerDemo() {
  const state = useScannerState();
  const actions = useScannerActions(state);
  return {
    isScanning: state.isScanning,
    scanResult: state.scanResult,
    errorMessage: state.errorMessage,
    ...actions,
  };
}

export default function App() {
  const props = useScannerDemo();
  return <SafeAreaView style={styles.container}><ScannerDemoContent {...props} /></SafeAreaView>;
}

const styles = {
  header: {
    fontSize: 30,
    margin: 20,
  },
  groupHeader: {
    fontSize: 20,
    marginBottom: 20,
  },
  group: {
    margin: 20,
    backgroundColor: '#fff',
    borderRadius: 10,
    padding: 20,
  },
  container: {
    flex: 1,
    backgroundColor: '#eee',
  },
  view: {
    flex: 1,
    height: 200,
  },
};
