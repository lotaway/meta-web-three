import '@testing-library/jest-native/extend-expect'

global.fetch = jest.fn(() =>
  Promise.resolve({
    ok: true,
    json: () => Promise.resolve({ code: '0000', data: null }),
    headers: new Headers({ 'content-type': 'application/json' }),
    status: 200,
  })
)

Object.defineProperty(globalThis, 'performance', {
  configurable: true,
  writable: true,
  value: {
    now: jest.fn(() => Date.now()),
    mark: jest.fn(),
    measure: jest.fn(),
    clearMarks: jest.fn(),
    clearMeasures: jest.fn(),
    getEntriesByType: jest.fn(() => []),
    getEntriesByName: jest.fn(() => []),
  },
})

global.IntersectionObserver = jest.fn().mockImplementation(() => ({
  observe: jest.fn(),
  unobserve: jest.fn(),
  disconnect: jest.fn(),
  takeRecords: jest.fn(),
}))

global.ResizeObserver = jest.fn().mockImplementation(() => ({
  observe: jest.fn(),
  unobserve: jest.fn(),
  disconnect: jest.fn(),
}))

Object.defineProperty(globalThis, 'matchMedia', {
  configurable: true,
  writable: true,
  value: jest.fn().mockImplementation((query) => ({
    matches: false,
    media: query,
    onchange: null,
    addListener: jest.fn(),
    removeListener: jest.fn(),
    addEventListener: jest.fn(),
    removeEventListener: jest.fn(),
    dispatchEvent: jest.fn(),
  })),
})

jest.mock('expo-image', () => ({
  Image: 'Image',
}))

jest.mock('expo-router', () => ({
  useRouter: () => ({
    push: jest.fn(),
    back: jest.fn(),
    replace: jest.fn(),
    prefetch: jest.fn(),
  }),
  useLocalSearchParams: () => ({}),
  useGlobalSearchParams: () => ({}),
  Link: ({ children, href }) => children || href,
  Href: ({ children }) => children,
  Stack: {
    Screen: 'Screen',
  },
  Tabs: {
    Screen: 'Screen',
  },
  useSegments: () => [],
  useRootLayout: () => ({ width: 375, height: 812 }),
}))

function mockCreateMemoryStorage() {
  const memory = new Map()
  const setEntries = (entries) => { entries.forEach(([key, value]) => memory.set(key, value)); return Promise.resolve() }
  const removeKeys = (keys) => { keys.forEach((key) => memory.delete(key)); return Promise.resolve() }
  const storage = {
    getItem: jest.fn((key) => Promise.resolve(memory.has(key) ? memory.get(key) : null)),
    setItem: jest.fn((key, value) => { memory.set(key, value); return Promise.resolve() }),
    removeItem: jest.fn((key) => { memory.delete(key); return Promise.resolve() }),
    clear: jest.fn(() => { memory.clear(); return Promise.resolve() }),
    getAllKeys: jest.fn(() => Promise.resolve([...memory.keys()])),
    multiGet: jest.fn((keys) => Promise.resolve(keys.map((key) => [key, memory.has(key) ? memory.get(key) : null]))),
    multiSet: jest.fn(setEntries),
    multiRemove: jest.fn(removeKeys),
  }
  return { __esModule: true, default: storage }
}

jest.mock('@react-native-async-storage/async-storage', () => mockCreateMemoryStorage())

function mockCreateReactQueryModule() {
  const originalModule = jest.requireActual('@tanstack/react-query')
  const queryClientHook = { invalidateQueries: jest.fn(), setQueryData: jest.fn(), getQueryData: jest.fn(), clear: jest.fn() }
  const queryClient = { setDefaultOptions: jest.fn(), getDefaultOptions: jest.fn(), clear: jest.fn(), invalidateQueries: jest.fn() }
  return {
    ...originalModule,
    useQuery: jest.fn(),
    useMutation: jest.fn(),
    useQueryClient: jest.fn(() => queryClientHook),
    QueryClient: jest.fn().mockImplementation(() => queryClient),
    useInfiniteQuery: jest.fn(),
    useQueries: jest.fn(),
  }
}

jest.mock('@tanstack/react-query', () => mockCreateReactQueryModule())

jest.mock('@stripe/stripe-react-native', () => ({
  init: jest.fn(),
  confirmPayment: jest.fn(({ clientSecret }) =>
    Promise.resolve(
      clientSecret
        ? { paymentIntent: { id: 'pi_test', status: 'succeeded' }, error: undefined }
        : {
            paymentIntent: undefined,
            error: {
              code: 'invalid_client_secret',
              message: 'clientSecret is required',
            },
          }
    )
  ),
  createPaymentSheet: jest.fn(() => Promise.resolve({})),
  presentPaymentSheet: jest.fn(() => Promise.resolve({})),
  retrievePaymentSheetParams: jest.fn(() => Promise.resolve({})),
}))

jest.mock('react-native-reanimated', () => {
  const Reanimated = require('react-native-reanimated/mock')
  Reanimated.default.call = () => {}
  return Reanimated
})

function mockCreateGestureHandlerModule() {
  const View = require('react-native').View
  const viewComponentNames = ['Swipeable', 'DrawerLayout', 'ScrollView', 'Slider', 'Switch', 'TextInput', 'ToolbarAndroid', 'ViewPagerAndroid', 'DrawerLayoutAndroid', 'WebView', 'NativeViewGestureHandler', 'TapGestureHandler', 'FlingGestureHandler', 'ForceTouchGestureHandler', 'LongPressGestureHandler', 'PanGestureHandler', 'PinchGestureHandler', 'RotationGestureHandler', 'RawButton', 'BaseButton', 'RectButton', 'BorderlessButton', 'FlatList']
  const components = Object.fromEntries(viewComponentNames.map(name => [name, View]))
  return { ...components, State: {}, gestureHandlerRootHOC: jest.fn(), Directions: {}, Gesture: {}, GestureDetector: ({ children }) => children, GestureHandlerRootView: View }
}

jest.mock('react-native-gesture-handler', () => mockCreateGestureHandlerModule())

jest.mock('expo-font', () => ({
  isLoaded: jest.fn(() => true),
  loadAsync: jest.fn(() => Promise.resolve()),
}))

jest.mock('expo-constants', () => ({
  default: {
    manifest: {},
    systemFonts: [],
  },
}))

jest.mock('expo-linking', () => ({
  openURL: jest.fn(() => Promise.resolve()),
  canOpenURL: jest.fn(() => Promise.resolve(true)),
  getInitialURL: jest.fn(() => Promise.resolve(null)),
  addEventListener: jest.fn(),
  removeEventListener: jest.fn(),
}))

jest.mock('expo-localization', () => ({
  locale: 'en-US',
  locales: ['en-US'],
  timezone: 'America/New_York',
  isRTL: false,
  region: 'US',
  getCalendars: jest.fn(() => []),
  getLocales: jest.fn(() => [{ languageTag: 'en-US' }]),
}))

console.error = jest.fn()
console.warn = jest.fn()
console.log = jest.fn()
