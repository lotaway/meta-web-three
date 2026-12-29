import { useState } from 'react';
import { useEvent } from 'expo';
import ScannerModule, { ScannerModuleView } from 'scanner-module';
import { Button, SafeAreaView, ScrollView, Text, View } from 'react-native';

type ScannerDemoProps = {
  eventValue?: string;
  loadedUrl: string;
  onLoad: (event: { nativeEvent: { url: string } }) => void;
};

function Group(props: { name: string; children: React.ReactNode }) {
  return (
    <View style={styles.group}>
      <Text style={styles.groupHeader}>{props.name}</Text>
      {props.children}
    </View>
  );
}

function ScannerViewSection({ loadedUrl, onLoad }: Pick<ScannerDemoProps, 'loadedUrl' | 'onLoad'>) {
  return (
    <Group name="Views">
      <ScannerModuleView url="https://www.example.com" onLoad={onLoad} style={styles.view} />
      <Text>{loadedUrl}</Text>
    </Group>
  );
}

function ScannerDemoContent({ eventValue, loadedUrl, onLoad }: ScannerDemoProps) {
  return (
    <ScrollView style={styles.container}>
      <Text style={styles.header}>Module API Example</Text>
      <Group name="Constants"><Text>{ScannerModule.PI}</Text></Group>
      <Group name="Functions"><Text>{ScannerModule.hello()}</Text></Group>
      <Group name="Async functions">
        <Button title="Set value" onPress={() => ScannerModule.setValueAsync('Hello from JS!')} />
      </Group>
      <Group name="Events"><Text>{eventValue}</Text></Group>
      <ScannerViewSection loadedUrl={loadedUrl} onLoad={onLoad} />
    </ScrollView>
  );
}

export default function App() {
  const event = useEvent(ScannerModule, 'onChange');
  const [loadedUrl, setLoadedUrl] = useState('');
  const onLoad = (value: { nativeEvent: { url: string } }) => setLoadedUrl(value.nativeEvent.url);
  return (
    <SafeAreaView style={styles.container}>
      <ScannerDemoContent eventValue={event?.value} loadedUrl={loadedUrl} onLoad={onLoad} />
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
