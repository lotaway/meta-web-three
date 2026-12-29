import { useState, type ReactNode } from 'react';
import ScannerModule, { ScannerModuleView } from 'scanner-module';
import { Button, SafeAreaView, ScrollView, Text, View } from 'react-native';

type ScannerDemoProps = {
  isScanning: boolean;
  scanResult: string;
  errorMessage: string;
  onStart: () => void;
  onStop: () => void;
  onScanSuccess: (event: { nativeEvent: { data: string } }) => void;
  onError: (event: { nativeEvent: { message: string } }) => void;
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
    <Group name="Views">
      <ScannerModuleView isScanning={isScanning} onScanSuccess={onScanSuccess} onError={onError} style={styles.view} />
      <Text>{scanResult}</Text>
      <Text>{errorMessage}</Text>
    </Group>
  );
}

function ScannerDemoContent(props: ScannerDemoProps) {
  return (
    <ScrollView style={styles.container}>
      <Text style={styles.header}>Module API Example</Text>
      <Group name="Constants"><Text>{ScannerModule.PI}</Text></Group>
      <Group name="Functions"><Text>{ScannerModule.hello()}</Text></Group>
      <Group name="Async functions">
        <Button title="Set value" onPress={() => ScannerModule.setValueAsync('Hello from JS!')} />
      </Group>
      <Group name="Scanner">
        <Button title="Start scanning" onPress={props.onStart} disabled={props.isScanning} />
        <Button title="Stop scanning" onPress={props.onStop} disabled={!props.isScanning} />
      </Group>
      <ScannerViewSection {...props} />
    </ScrollView>
  );
}

export default function App() {
  const [isScanning, setIsScanning] = useState(false);
  const [scanResult, setScanResult] = useState('');
  const [errorMessage, setErrorMessage] = useState('');
  const onStart = () => {
    setErrorMessage('');
    setIsScanning(true);
  };
  const onStop = () => setIsScanning(false);
  const onScanSuccess = (event: ScannerDemoProps['onScanSuccess'] extends (value: infer T) => void ? T : never) => {
    setScanResult(event.nativeEvent.data);
    setIsScanning(false);
  };
  const onError = (event: ScannerDemoProps['onError'] extends (value: infer T) => void ? T : never) => {
    setErrorMessage(event.nativeEvent.message);
    setIsScanning(false);
  };
  return (
    <SafeAreaView style={styles.container}>
      <ScannerDemoContent
        isScanning={isScanning}
        scanResult={scanResult}
        errorMessage={errorMessage}
        onStart={onStart}
        onStop={onStop}
        onScanSuccess={onScanSuccess}
        onError={onError}
      />
    </SafeAreaView>
  );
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
