module.exports = {
  preset: 'jest-expo',
  setupFilesAfterEnv: [
    '<rootDir>/jest.setup.js',
    '<rootDir>/jest.setupAfterEnv.js',
  ],
  transformIgnorePatterns: [
    'node_modules/(?!((jest-)?react-native|@react-native(-community)?)|expo(nent)?|@expo(nent)?/.*|@expo-google-fonts/.*|react-navigation|@react-navigation/.*|@unimodules/.*|unimodules|sentry-expo|native-base|react-native-svg|@tanstack/react-query|@testing-library)',
  ],
  moduleFileExtensions: ['ts', 'tsx', 'js', 'jsx', 'json', 'node'],
  
  
  
  
  
  collectCoverageFrom: [
    'src/lib/api/errors.ts',
    'src/lib/api/baseUrl.ts',
    'src/lib/api/client.ts',
    'src/lib/auth/tokenStorage.ts',
    'src/lib/responsive/breakpoints.ts',
    'src/lib/performance/useInfiniteScroll.tsx',
    'src/lib/payment/index.ts',
    'src/components/ErrorBoundary.tsx',
    'src/components/order/ActionButtons.tsx',
    'src/components/profile/ProfileMenuCell.tsx',
    'src/contexts/AuthContext.tsx',
  ],
  coverageThreshold: {
    global: {
      branches: 50,
      functions: 50,
      lines: 50,
      statements: 50,
    },
  },
  testMatch: [
    '**/__tests__/**/*.test.{ts,tsx}',
    '**/*.test.{ts,tsx}',
    '**/*.spec.{ts,tsx}',
  ],
  moduleNameMapper: {
    
    
    
    '^@/components/(order|profile|product|checkout|refund)/(.*)$': '<rootDir>/src/components/$1/$2',
    '^@/lib/(.*)$': '<rootDir>/src/lib/$1',
    '^@/(.*)$': '<rootDir>/$1',
    '^@components/(.*)$': '<rootDir>/components/$1',
    '^@hooks/(.*)$': '<rootDir>/hooks/$1',
    '^@utils/(.*)$': '<rootDir>/utils/$1',
  },
  
  
  
  
  
  verbose: true,
  collectCoverage: process.env.COVERAGE === 'true',
  coverageReporters: ['text', 'lcov', 'html', 'clover'],
  coverageDirectory: '<rootDir>/coverage',
  testPathIgnorePatterns: [
    '/node_modules/',
    '/e2e/',
    '/android/',
    '/ios/',
  ],
}
