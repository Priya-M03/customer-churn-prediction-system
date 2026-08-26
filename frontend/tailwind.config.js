/** @type {import('tailwindcss').Config} */
export default {
  darkMode:'class',
  content:['./index.html','./src/**/*.{js,ts,jsx,tsx}'],
  theme:{extend:{
    colors:{
      line:'#293531',
      'panel':'#0f1514',
      'panel-raised':'#171f1d',
      signal:'#9B82D8',
      'signal-bright':'#B09AE6',
      'signal-dark':'#8068BE',
      'risk-low':'#70B89D',
      'risk-high':'#D47F8B',
      'ink-1':'#E7EBE6',
      'ink-2':'#CBD3CD',
      'ink-3':'#78837E',
      primary:{50:'#29223D',100:'#382F4D',200:'#493D61',300:'#6E5C91',400:'#8068BE',500:'#9B82D8',600:'#B09AE6',700:'#C1B1EE',800:'#D7CCF5',900:'#EEE9FA'},
      secondary:{50:'#19342C',100:'#23483C',400:'#70B89D',500:'#70B89D',600:'#8BC8B0'},
      success:{50:'#19342C',100:'#23483C',500:'#70B89D',600:'#8BC8B0'},
      warning:{50:'#382F20',100:'#4B3D26',500:'#D2AA63',600:'#E0BB7D'},
      danger:{50:'#38252A',100:'#4A2C33',500:'#D47F8B',600:'#E19AA3'},
      ink:{900:'#E7EBE6',700:'#CBD3CD',500:'#9DA8A2',300:'#78837E'},
      surface:{50:'#080B0B',100:'#111817',border:'#293531'}
    },
    fontFamily:{display:['"Space Grotesk"','ui-sans-serif','system-ui','sans-serif'],body:['"Inter"','ui-sans-serif','system-ui','sans-serif'],mono:['"JetBrains Mono"','ui-monospace','monospace']},
    boxShadow:{soft:'0 1px 2px rgba(0,0,0,.25),0 8px 24px rgba(0,0,0,.25)',card:'0 14px 40px -28px rgba(0,0,0,.9),inset 0 1px 0 rgba(255,255,255,.025)'},
    keyframes:{slideIn:{'0%':{transform:'translateX(100%)'},'100%':{transform:'translateX(0)'}},fadeIn:{'0%':{opacity:0,transform:'translateY(4px)'},'100%':{opacity:1,transform:'translateY(0)'}},pulseRing:{'0%':{boxShadow:'0 0 0 0 rgba(155,130,216,.25)'},'100%':{boxShadow:'0 0 0 10px rgba(155,130,216,0)'}}},
    animation:{fadeIn:'fadeIn .42s ease-out',slideIn:'slideIn .28s ease-out',pulseRing:'pulseRing 1.8s cubic-bezier(.4,0,.6,1) infinite'}
  }},plugins:[]
}
